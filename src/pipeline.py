"""端到端流程编排（模块 M11）。

依据 docs/03 §1.1，Pipeline Controller 以**纯 Python** 编排四个阶段：

    step_parse（Phase0 解析） → step_analyze（Phase1 分析）
    → step_generate（Phase2 生成） → step_check（Phase3 检查）

其中 ``step_generate`` 入口设有 **ReviewGate 硬门禁**（依据李工评审意见）：
存在 ``needs_review=1`` 的需求时拒绝生成。
"""

from __future__ import annotations

import json
import sys
import threading
import os
import time
from pathlib import Path
from typing import Any, Callable

from loguru import logger

from src.analyzer.chunker import SemanticChunker
from src.analyzer.requirement_classifier import RequirementClassifier
from src.analyzer.requirement_extractor import RequirementExtractor
from src.analyzer.risk_detector import RiskDetector, RiskItem
from src.analyzer.scoring_analyzer import ScoringAnalyzer, ScoringItem, ScoringStatusReport
from src.checker.compliance_engine import ComplianceEngine
from src.checker.quality_assessor import QualityAssessor
from src.checker.response_checker import ResponseChecker
from src.config import PROJECT_ROOT, AppConfig, get_config
from src.database.db_manager import DatabaseManager, new_id
from src.generator.document_factory import BatchResult, DocumentFactory
from src.generator.generators.base import GenerationContext
from src.generator.prompt_builder import PromptBuilder
from src.knowledge.ingestion import KnowledgeIngestor
from src.knowledge.knowledge_manager import KnowledgeManager
from src.knowledge.rag_retriever import RAGRetriever
from src.llm.llm_router import LLMRouter
from src.models.document import DocumentBlock, ParsedDocument
from src.models.proposal import (
    PROJECT_ANALYZING,
    PROJECT_COMPLETED,
    PROJECT_GENERATING,
    PROJECT_PARSED,
    PROJECT_PARSING,
    SECTION_FAILED,
    SECTION_REGENERATED,
    SECTION_THIN_THRESHOLD,
    BidSection,
    ComplianceReport,
)
from src.models.requirement import RequirementAnalysis, RequirementPoint
from src.output.docx_exporter import DocxExporter

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "output"

#: 默认一键生成的技术标文档
DEFAULT_DOC_TYPES: tuple[str, ...] = ("DOC-06",)

#: 技术方案文档编号（合规检查与章节预览以它为主）
TECH_DOC_TYPE = "DOC-06"

#: 章节快照来源（FR-056）：页面上要能说清"这一版是怎么来的"
SECTION_SOURCE_LABELS: dict[str, str] = {
    "generate": "首次生成",
    "edit": "人工修改",
    "regen": "单章重新生成",
    "doc_regen": "整篇重新生成",
    "rollback": "回滚前留档",
}

#: 数据库备份目录（FR-059）：备份与库同盘但不进版本库，便于整体拷走
BACKUP_DIR = PROJECT_ROOT / "data" / "db" / "backups"

#: "过程性说明"标记词（实证 #28，2026-09-17 真实成稿复核）
#:   模型在**信息不足**（该章没有对应招标要求、检索/公司信息为空）时会写出
#:   "由于当前任务输入中未提供…无法生成"这类说明——它不报错、状态仍是 ok，
#:   却是一整段**废内容**：实测 11 章里有 4 章如此（约 2500 字）。
#:   生成侧已按"建设性降级"修复（见 config/prompts/section_write），
#:   这里再加一道**生成后检测**：再犯也能被查出来，而不是悄悄混进成稿。
META_COMMENTARY_MARKERS: tuple[str, ...] = (
    "未提供", "无法生成", "无法在不", "强行生成", "不得编造", "任务输入",
    "输入缺失", "本章需响应的招标要求", "根据投标方案撰写", "为避免投标技术标书",
)


def _usage_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """两次 token 快照之差（"本次生成"用量；成本按增量估算）。"""
    def _diff(key: str) -> int:
        return int(after.get(key) or 0) - int(before.get(key) or 0)

    cost_before, cost_after = before.get("cost_estimate"), after.get("cost_estimate")
    delta_cost = None
    if cost_after is not None:
        delta_cost = round(float(cost_after) - float(cost_before or 0), 4)
    return {
        "input_tokens": max(_diff("input_tokens"), 0),
        "output_tokens": max(_diff("output_tokens"), 0),
        "total_tokens": max(_diff("total_tokens"), 0),
        "calls": max(_diff("calls"), 0),
        "cost_estimate": delta_cost,
        "currency": after.get("currency", "CNY"),
        "pricing_configured": bool(after.get("pricing_configured")),
    }


def _dir_stats(directory: Path) -> tuple[int, int]:
    """统计目录内文件数与总字节数（不存在返回 0,0）。"""
    if not directory.is_dir():
        return 0, 0
    files = size = 0
    for path in directory.rglob("*"):
        try:
            if path.is_file():
                files += 1
                size += path.stat().st_size
        except OSError:
            continue
    return files, size


def _remove_output_dir(directory: Path) -> tuple[int, int]:
    """删除某项目的产物目录，返回 ``(文件数, 字节数)``。

    安全约束：**只允许删除 ``data/output`` 下的直接子目录**（防误删）。
    """
    directory = Path(directory)
    if not directory.is_dir():
        return 0, 0                                   # 没有产物目录：无需清理，不是错误
    try:
        if directory.parent.resolve() != Path(DEFAULT_OUTPUT_DIR).resolve():
            logger.warning("拒绝清理产物（不在输出目录下）: {}", directory)
            return 0, 0
    except OSError:
        return 0, 0

    files, size = _dir_stats(directory)
    for path in sorted(directory.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        try:
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                path.rmdir()
        except OSError as exc:                       # noqa: PERF203 - 单个文件失败不中断
            logger.warning("删除产物失败: {} ({})", path, exc)
    try:
        directory.rmdir()
    except OSError:
        pass
    return files, size


def _stderr_sink(message: str) -> None:
    """把日志写到"当前的" ``sys.stderr``。

    直接 ``logger.add(sys.stderr)`` 会**捕获当时的流对象**：pytest 等框架
    替换并关闭捕获流后，loguru 仍往已关闭的流写，进程退出时报
    ``ValueError: I/O operation on closed file``，并吞掉测试摘要输出
    （2026-09-17 实证 #23）。此处在每次写日志时动态解析 ``sys.stderr``，
    并容忍流已关闭的情况。
    """
    stream = sys.stderr
    if stream is None:
        return
    try:
        stream.write(message)
    except ValueError:                      # 流已被框架关闭 → 静默丢弃，不影响业务
        pass

#: 一键生成全部 16 种文档时的顺序（技术方案优先，供其他文档复用）
FULL_DOC_TYPES: tuple[str, ...] = (
    "DOC-06", "DOC-01", "DOC-02", "DOC-03", "DOC-04", "DOC-05",
    "DOC-07", "DOC-08", "DOC-09", "DOC-10", "DOC-11", "DOC-12",
    "DOC-13", "DOC-14", "DOC-15", "DOC-16",
)


class _ActiveRegistry:
    """线程安全的活动项目登记表（防同一项目重复并发分析）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: set[str] = set()

    def add_if_absent(self, key: str) -> bool:
        with self._lock:
            if key in self._active:
                return False
            self._active.add(key)
            return True

    def discard(self, key: str) -> None:
        with self._lock:
            self._active.discard(key)


class AnalysisInProgressError(RuntimeError):
    """同一项目已在分析中（防重复触发）。"""


class ReviewGateError(RuntimeError):
    """存在待人工复核的需求，已阻断生成。"""

    def __init__(self, pending_count: int) -> None:
        self.pending_count = pending_count
        super().__init__(
            f"存在 {pending_count} 条待人工复核的需求，已阻断生成。\n"
            f"请先在「需求审核」中确认其等级（或显式关闭 review_gate.enabled）后再试。"
        )


class StageError(RuntimeError):
    """流程阶段缺失（跳步调用，FR-024 阶段级门禁）。

    消息即行动指引：告诉用户缺哪个前置阶段、去哪一页补做。
    """


class BidWritingPipeline:
    """投标文件编写主流程。"""

    def __init__(self, config: AppConfig | None = None,
                 db_manager: DatabaseManager | None = None,
                 ensure_knowledge_base: bool = True) -> None:
        self.config = config or get_config()
        self.db = db_manager or DatabaseManager(self.config.database.path)
        self.db.init_db()

        self._setup_logging()

        # 能力层
        self.prompts = PromptBuilder()
        self.llm_router = LLMRouter(self.config.llm)
        self.knowledge = KnowledgeManager(self.config)
        self.rag = RAGRetriever(self.config, self.knowledge)
        self.factory = DocumentFactory(
            self.config,
            llm_router=self.llm_router,
            prompt_builder=self.prompts,
            knowledge_manager=self.knowledge,
            rag_retriever=self.rag,
            db_manager=self.db,
        )
        self.classifier = RequirementClassifier(self.config)
        self.extractor = RequirementExtractor(
            self.config, self.llm_router, self.prompts, self.classifier
        )
        self.scorer = ScoringAnalyzer(self.config, self.llm_router, self.prompts)
        self.risk_detector = RiskDetector(self.config, self.llm_router, self.prompts)
        self.checker = ResponseChecker(self.config, self.llm_router, self.prompts)
        self.compliance = ComplianceEngine(self.config)
        self.assessor = QualityAssessor(self.config, self.llm_router, self.prompts)
        self.ingestor = KnowledgeIngestor(self.config, self.knowledge, self.db)

        # 运行期缓存
        self._sections: dict[str, list[BidSection]] = {}
        self._scoring: dict[str, list[ScoringItem]] = {}
        self._scoring_status: dict[str, Any] = {}
        self._risks: dict[str, list[RiskItem]] = {}
        #: 最近一次生成的文档对象（含章节正文，供 Web 前端在线预览）
        self._documents: dict[str, dict[str, Any]] = {}
        #: 最近一次生成是否因检索不可用而降级（FR-044；页 2 生成前提示用）
        self._rag_status: dict[str, bool] = {}
        #: 最近一次**导出后**的暗标自查结果（FR-057 反向验收；页 2/页 5 展示用）
        self._blind_status: dict[str, dict[str, Any]] = {}
        #: 正在分析中的项目（防重复触发导致多路 LLM 调用互抢资源）
        self._analyzing = _ActiveRegistry()

        if ensure_knowledge_base:
            self._ensure_knowledge_base()

    # ------------------------------------------------------------------ #
    # 初始化
    # ------------------------------------------------------------------ #
    def _setup_logging(self) -> None:
        cfg = self.config.logging
        log_file = PROJECT_ROOT / cfg.file
        log_file.parent.mkdir(parents=True, exist_ok=True)
        logger.remove()
        # 测试运行时不再写 stderr：pytest 的捕获管道按**本地编码**（中文 Windows 为 GBK）
        # 读取 UTF-8 日志，会在其读取线程里抛 UnicodeDecodeError（噪音，且与本项目无关）。
        # 日志照常写文件，测试里要查日志看文件即可。
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            logger.add(_stderr_sink, level=cfg.level, colorize=False)
        logger.add(str(log_file), level=cfg.level, rotation=cfg.rotation,
                   retention=cfg.retention, encoding="utf-8")

    def _ensure_knowledge_base(self) -> None:
        """首次运行时导入预置知识库数据（幂等，失败不阻塞）。"""
        try:
            if all(self.knowledge.get_kb_stats(kb)["count"] > 0 for kb in ("company", "rule")):
                return
            result = self.ingestor.ingest_all_defaults()
            logger.info("预置知识库初始化: {}", result)
        except Exception as exc:  # noqa: BLE001 - 知识库不可用不应阻塞主流程
            logger.warning("预置知识库初始化失败（可稍后手动导入）: {}", exc)

    # ------------------------------------------------------------------ #
    # Phase 0：解析
    # ------------------------------------------------------------------ #
    def step_parse(self, file_path: str | Path, parsed_raw: dict | None = None) -> str:
        """解析招标文件并落库，返回 ``project_id``。

        Args:
            file_path: 招标文件路径。
            parsed_raw: 已解析的 MinerU 结果（测试/离线场景可注入，跳过 API 调用）。
        """
        started = time.time()
        path = Path(file_path)
        project_id = new_id("P")
        project_id = self.db.create_project(
            name=self._infer_project_name(path),
            tender_file=str(path),
            project_id=project_id,
        )
        self.db.update_project_status(project_id, PROJECT_PARSING)

        from src.parser.document_standardizer import DocumentStandardizer

        if parsed_raw is None:
            parsed_raw = self._call_mineru(path)
        document = DocumentStandardizer().standardize(parsed_raw, path.name, doc_id=project_id)
        self._save_raw_parsed(project_id, parsed_raw)      # FR-019：原始产物留存（可重放调参）

        info = document.project_info
        self.db.update_project_meta(
            project_id,
            name=info.get("project_name") or self._infer_project_name(path),
            buyer_name=info.get("buyer_name", ""),
            project_code=info.get("project_code", ""),
            total_pages=document.total_pages,
        )
        self.db.insert_parsed_document(
            doc_id=project_id,
            project_id=project_id,
            source_file=path.name,
            total_pages=document.total_pages,
            total_blocks=document.total_blocks,
            raw_markdown="\n".join(b.markdown for b in document.blocks),
            heading_tree=document.heading_tree,
            metadata_json=info,
        )
        self.db.insert_document_blocks(project_id, document.blocks)
        self.db.update_project_status(project_id, PROJECT_PARSED)
        self.db.log_operation("parse", project_id=project_id, detail=path.name,
                              duration_sec=round(time.time() - started, 2))
        logger.info("解析完成: project_id={} 内容块={}", project_id, document.total_blocks)
        return project_id

    def _call_mineru(self, path: Path) -> dict:
        import os

        from src.parser.mineru_parser import MinerUAPIParser

        parser = MinerUAPIParser(
            self.config.parser,
            api_key=os.getenv("MINERU_API_KEY", ""),
            base_url=os.getenv("MINERU_API_BASE_URL", ""),
        )
        return parser.parse(path)

    # ------------------------------------------------------------------ #
    # 原始解析产物留存与重放（FR-019，C17；实证 #18 的教训：
    # "标题为何丢"当时只能靠推断——没有原始 content_list 就无法复核/重放调参）
    # ------------------------------------------------------------------ #
    @staticmethod
    def _raw_parsed_path(project_id: str) -> Path:
        return PROJECT_ROOT / "data" / "parsed" / f"{project_id}.json"

    def _save_raw_parsed(self, project_id: str, parsed_raw: dict) -> str | None:
        """把 MinerU 原始返回原样落盘（失败不阻塞主流程，只告警）。"""
        try:
            path = self._raw_parsed_path(project_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(parsed_raw, ensure_ascii=False, indent=1),
                            encoding="utf-8")
            return str(path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("原始解析产物落盘失败（不影响主流程）: {}", exc)
            return None

    def replay_parse(self, project_id: str) -> Any:
        """按落盘的原始产物**重新标准化**（调试入口，不进主流程、不写库）。

        用途：标题推断等标准化规则调参时，直接重放历史文档，
        无需重新调 MinerU API（省时省钱且结果可复现）。
        """
        from src.parser.document_standardizer import DocumentStandardizer

        path = self._raw_parsed_path(project_id)
        if not path.exists():
            raise FileNotFoundError(
                f"项目 {project_id} 没有留存的原始解析产物（{path}）。"
                "该功能适用于本功能上线后新解析的项目。")
        raw = json.loads(path.read_text(encoding="utf-8"))
        source_file = ""
        row = self.db.query_one(
            "SELECT source_file FROM parsed_documents WHERE id = ?", (project_id,))
        if row:
            source_file = row["source_file"] or ""
        return DocumentStandardizer().standardize(raw, source_file or f"{project_id}.pdf",
                                                  doc_id=project_id)

    @staticmethod
    def _infer_project_name(path: Path) -> str:
        return path.stem or "未命名项目"

    # ------------------------------------------------------------------ #
    # Phase 1：分析
    # ------------------------------------------------------------------ #
    def step_analyze(self, project_id: str,
                     progress: Callable[[str, int, int], None] | None = None,
                     ) -> RequirementAnalysis:
        """分块 → 需求提取 → 等级判定 → 评分标准 / 风险识别。

        ``progress(phase, done, total)``：可选进度回调。逐块调用 LLM 可能耗时数十秒，
        前端据此展示进度，避免被误判为卡死。

        并发保护：同一项目已在分析中时抛 :class:`AnalysisInProgressError`，
        避免重复点击导致多路 LLM 调用互抢资源。
        """
        started = time.time()
        if not self._analyzing.add_if_absent(project_id):
            raise AnalysisInProgressError(
                f"项目 {project_id} 正在分析中，请等待完成（勿重复点击）"
            )
        try:
            return self._analyze_locked(project_id, progress, started)
        finally:
            self._analyzing.discard(project_id)

    def _analyze_locked(self, project_id: str,
                        progress: Callable[[str, int, int], None] | None,
                        started: float) -> RequirementAnalysis:
        def _emit(phase: str, done: int = 0, total: int = 0) -> None:
            if progress is None:
                return
            try:
                progress(phase, done, total)
            except Exception:  # noqa: BLE001 - 回调异常不影响主流程
                pass

        self.db.update_project_status(project_id, PROJECT_ANALYZING)

        document = self._load_parsed_document(project_id)
        _emit("分块中", 0, 0)
        chunks = SemanticChunker(self.config.chunking).chunk(document)

        # 评分标准（先于需求提取：其结果作为 D25 评分驱动识别通道的输入；失败不阻塞）
        _emit("分析评分标准", 0, 0)
        try:
            scoring_report = self.scorer.analyze_with_status(document)   # FR-020 三态
            self._scoring[project_id] = scoring_report.items
            self._scoring_status[project_id] = scoring_report
            self._persist_scoring(project_id, scoring_report.items)
        except Exception as exc:  # noqa: BLE001
            logger.warning("评分标准分析失败: {}", exc)
            self._scoring[project_id] = []
            self._scoring_status[project_id] = ScoringStatusReport(status="no_hit")

        # 需求提取（LLM 失败不影响整体，关键字规则仍可兜底）
        _emit("提取需求点", 0, len(chunks))

        def _chunk_progress(done: int, total: int) -> None:
            _emit("提取需求点", done, total)

        try:
            analysis = self.extractor.extract(
                document, chunks, scoring_items=self._scoring.get(project_id, []),
                progress=_chunk_progress)
        except Exception as exc:  # noqa: BLE001
            logger.error("需求提取失败，降级为空结果: {}", exc)
            analysis = RequirementAnalysis(doc_id=document.doc_id, project_id=project_id)
        _emit("识别风险点", 0, 0)

        analysis.project_id = project_id
        for req in analysis.requirements:
            if not req.req_id.startswith(f"{project_id}-"):
                req.req_id = f"{project_id}-{req.req_id}" if req.req_id else f"{project_id}-REQ"
        self.db.insert_requirements(project_id, analysis.requirements)

        # 风险识别（失败不阻塞）
        try:
            self._risks[project_id] = self.risk_detector.detect(document)
        except Exception as exc:  # noqa: BLE001
            logger.warning("风险点识别失败: {}", exc)
            self._risks[project_id] = []

        self.db.log_operation(
            "extract", project_id=project_id,
            detail=json.dumps(
                {**analysis.summary(),
                 "failed_chunks": analysis.failed_chunks,
                 "fallback_chunks": analysis.fallback_chunks},
                ensure_ascii=False),
            duration_sec=round(time.time() - started, 2))
        logger.info("分析完成: project_id={} {}", project_id, analysis.summary())
        # 状态闭环（2026-09-17 实证 #23）：此前只有 run_full 写终态，
        # Web 端分步走（解析 → 分析 → 生成 → 检查）的项目会永远停在 analyzing/generating。
        self.db.update_project_status(project_id, PROJECT_PARSED)
        return analysis

    def _persist_scoring(self, project_id: str, items: list[ScoringItem]) -> None:
        for item in items:
            self.db.execute(
                """INSERT INTO scoring_criteria
                   (project_id, section_name, max_score, scoring_factors, source_text)
                   VALUES (?, ?, ?, ?, ?)""",
                (project_id, item.section_name, item.max_score,
                 json.dumps(item.scoring_factors, ensure_ascii=False), item.source_text),
            )

    def _load_parsed_document(self, project_id: str) -> ParsedDocument:
        """从数据库重建 ParsedDocument。"""
        doc_row = self.db.query_one(
            "SELECT * FROM parsed_documents WHERE id = ?", (project_id,))
        blocks: list[DocumentBlock] = []
        for row in self.db.get_document_blocks(project_id):
            try:
                heading = json.loads(row["heading_path"] or "[]")
            except json.JSONDecodeError:
                heading = []
            blocks.append(DocumentBlock(
                block_id=row["id"],
                block_type=row["block_type"],
                content=row["content"] or "",
                markdown=row["markdown"] or "",
                page_number=row["page_number"] or 0,
                heading_path=heading,
                table_html=row["table_html"],
                block_order=row["block_order"] or 0,
            ))

        info: dict = {}
        if doc_row and doc_row["metadata_json"]:
            try:
                info = json.loads(doc_row["metadata_json"])
            except json.JSONDecodeError:
                info = {}
        info.setdefault("project_id", project_id)

        return ParsedDocument(
            doc_id=project_id,
            source_file=(doc_row["source_file"] if doc_row else ""),
            total_pages=(doc_row["total_pages"] if doc_row else 0),
            blocks=blocks,
            project_info=info,
        )

    # ------------------------------------------------------------------ #
    # Phase 2：生成（含 ReviewGate）
    # ------------------------------------------------------------------ #
    def step_generate(self, project_id: str,
                      doc_types: list[str] | None = None,
                      workers: int | None = None,
                      progress: Callable[[str, int, int], None] | None = None,
                      cancel_check: Callable[[], bool] | None = None) -> dict[str, Any]:
        """生成指定文档；入口执行 ReviewGate 校验。

        ``workers``：并发文档数；None 时取 ``config.generation.workers``
        （文档间相互独立，LLM 调用 I/O 密集，线程池并行缩短总时长）。

        ``progress(phase, done, total)``：**文档粒度**进度回调（FR-034）——
        生成过程可能持续数分钟，前端据此展示"正在生成第几个文档"，
        避免用户面对黑盒等待（易标/智标同款做法）。
        """
        started = time.time()
        self._ensure_analysis_done(project_id)       # FR-024 阶段门禁：未分析不得生成
        self._check_review_gate(project_id)          # 占位项含待复核标记 → 在此被拦截

        targets = list(doc_types or DEFAULT_DOC_TYPES)
        context = self.build_generation_context(project_id, targets[0])
        self.db.update_project_status(project_id, PROJECT_GENERATING)
        doc_names = self._doc_type_names()

        def _emit(doc_type: str, done: int, total: int) -> None:
            if progress is None:
                return
            try:
                progress(f"生成 {doc_type} {doc_names.get(doc_type, '')}".strip(), done, total)
            except Exception:  # noqa: BLE001 - 回调异常不影响生成
                pass

        usage_before = self.llm_usage()                        # FR-055：本次生成的 token 用量
        result: BatchResult = self.factory.generate_all(
            targets, context,
            workers=workers if workers is not None else self.config.generation.workers,
            doc_timeout_sec=self.config.generation.doc_timeout_sec,
            on_progress=_emit,
            cancel_check=cancel_check)
        self._documents[project_id] = dict(result.documents)
        self._persist_tasks(project_id, result)
        self._persist_sections(project_id, result, context.version)   # D37：章节落库

        # 缓存技术方案章节，供后续检查与模拟评标使用
        tech = result.documents.get("DOC-06")
        if tech and tech.ok and tech.sections:
            self._sections[project_id] = list(tech.sections)

        rag_degraded = any(doc.rag_degraded for doc in result.documents.values())
        self._rag_status[project_id] = rag_degraded      # 页 2 生成前提示"检索是否可用"
        # C24/FR-031：本次被排除的示例数据条数（知识库无真实资料时的如实交代）
        example_excluded = sum(int(getattr(doc, "example_excluded", 0) or 0)
                               for doc in result.documents.values())
        usage = _usage_delta(usage_before, self.llm_usage())   # FR-055：本次用量
        self.db.log_operation(
            "generate", project_id=project_id,
            detail=json.dumps({**result.to_dict(), "rag_degraded": rag_degraded,
                               "example_excluded": example_excluded,
                               "usage": usage}, ensure_ascii=False)[:1600],
            duration_sec=round(time.time() - started, 2))
        payload = result.to_dict()
        payload["rag_degraded"] = rag_degraded       # FR-044：溯源空的原因可区分
        payload["example_excluded"] = example_excluded   # C24：示例数据排除条数
        payload["usage"] = usage                     # FR-055：token/成本可展示
        # 状态闭环（2026-09-17 实证 #23）：此前只有 run_full 写终态，
        # Web 端分步走（解析 → 分析 → 生成 → 检查）会永久停在 generating。
        # 全部文档失败 → 退回"已分析"（可重试）；只要有文档成功即视为本阶段完成。
        self.db.update_project_status(
            project_id, PROJECT_COMPLETED if result.succeeded else PROJECT_PARSED)
        return payload

    def last_generated(self, project_id: str) -> dict[str, Any]:
        """最近一次生成的文档对象（含章节正文，供 Web 前端在线预览）。"""
        return dict(self._documents.get(project_id, {}))

    # ------------------------------------------------------------------ #
    # 章节持久化与人工修改（D37 / FR-035）
    # ------------------------------------------------------------------ #
    def _doc_type_names(self) -> dict[str, str]:
        return {doc_id: spec.name for doc_id, spec in self.config.bid_document_types().items()}

    def _persist_sections(self, project_id: str, result: BatchResult, version: int) -> int:
        """把本次生成的章节正文落库（结构化章节从此成为可查、可改的事实源）。

        FR-056：落库是**覆盖式**的（同文档同版本先删后插），因此写入前先给旧内容
        留快照——整篇重生成是全流程里最容易"一键抹掉人工修改"的动作。
        """
        saved = 0
        for doc_type, doc in result.documents.items():
            if not (doc.ok and doc.sections):
                continue
            snapped = self.db.snapshot_document_sections(project_id, doc_type, version,
                                                        source="doc_regen")
            if snapped:
                logger.info("整篇重生成前留快照: {} {} 章", doc_type, snapped)
            saved += self.db.insert_bid_sections(project_id, doc_type, version, doc.sections)
        if saved:
            logger.info("章节落库完成: project_id={} 版本={} 章节={}", project_id, version, saved)
            self._trim_history(project_id)
        return saved

    def generated_doc_types(self, project_id: str) -> list[str]:
        """已生成过（且落库有章节）的文档类型。"""
        rows = self.db.query(
            "SELECT DISTINCT doc_type FROM bid_sections WHERE project_id = ? ORDER BY doc_type",
            (project_id,),
        )
        return [row["doc_type"] for row in rows]

    def load_document_sections(self, project_id: str, doc_type: str,
                               version: int | None = None) -> list[BidSection]:
        """按文档类型读取已落库的章节（默认最新版本）。

        与 :meth:`load_sections` 的区别：本方法**只认数据库**，
        因此包含人工修改后的内容，且服务重启后依然可取。
        """
        sections: list[BidSection] = []
        for row in self.db.get_bid_sections(project_id, doc_type=doc_type, version=version):
            try:
                req_ids = json.loads(row["responding_req_ids"] or "[]")
            except json.JSONDecodeError:
                req_ids = []
            try:
                kb_citations = json.loads(row["kb_citations"] or "[]")
            except (json.JSONDecodeError, KeyError):
                kb_citations = []
            sections.append(BidSection(
                section_id=row["id"],
                title=row["title"] or "",
                level=int(row["level"] or 1),
                content=row["content"] or "",
                responding_req_ids=req_ids,
                kb_citations=kb_citations,
                gen_status=row["gen_status"] or "ok",     # D58：失败章节可识别
            ))
        return sections

    # ------------------------------------------------------------------ #
    # 引用溯源（FR-026/FR-027，批次 3）
    # ------------------------------------------------------------------ #
    def citation_report(self, project_id: str, doc_type: str = TECH_DOC_TYPE) -> dict:
        """章节级引用溯源报告：每章"响应了哪些需求点 + 引用了哪些知识库条目"。

        定位信息全部来自落库字段（需求点的章节路径/页码、知识库条目的来源文件），
        不做任何猜测（D38）。未关联知识库的章节 citations 为空（如实呈现）。
        """
        requirements = {r.req_id: r for r in
                        self.load_requirements(project_id, include_placeholders=False)}
        sections = self.load_document_sections(project_id, doc_type)

        section_rows: list[dict] = []
        kb_counter: dict[str, int] = {}
        for section in sections:
            responding = []
            for req_id in section.responding_req_ids:
                req = requirements.get(req_id)
                responding.append({
                    "req_id": req_id,
                    "description": (req.description or req.source_text[:60]) if req else "",
                    "location": ((" / ".join(req.source_heading_path) + " · ") if req and req.source_heading_path else "")
                                + (f"第 {req.source_page + 1} 页" if req and req.source_page is not None else "未定位"),
                    "level": req.mandatory_level if req else "",
                    "source_text": req.source_text if req else "",
                    "keywords": (req.mandatory_keywords or []) if req else [],
                })
            citations = section.kb_citations or []
            for citation in citations:
                key = citation.get("source") or "（未记录来源）"
                kb_counter[key] = kb_counter.get(key, 0) + 1
            section_rows.append({
                "section_id": section.section_id,
                "title": section.title,
                "word_count": len(section.content or ""),
                "responding": responding,
                "citations": citations,
            })

        return {
            "doc_type": doc_type,
            "sections": section_rows,
            "kb_source_counts": dict(sorted(kb_counter.items(), key=lambda kv: -kv[1])),
        }

    # ------------------------------------------------------------------ #
    # 生成增强（D58，2026-09-17）
    #   ① 生成前可知"用什么模型/并发多少/检索是否可用"；
    #   ② 生成后可知"哪些文档/章节需要人工处理"；
    #   ③ 单章可**重新生成**（不重跑整篇），失败文档可一键重试。
    # ------------------------------------------------------------------ #
    def build_generation_context(self, project_id: str, doc_type: str | None = None,
                                 version: int | None = None) -> GenerationContext:
        """构造生成上下文（``step_generate`` 与单章重生成共用同一套输入）。

        ⚠ **实测缺口修复（2026-09-17）**：`context.sections` 此前**从不赋值**，
        导致 `DOC-15 模拟评标报告` 在任何正常路径下都只报"缺少待评估的技术方案章节"
        ——它要评估的就是**已落库的技术标章节**，这里必须填上
        （技术与合规报告类生成器都读这个字段）。
        """
        doc = doc_type or DEFAULT_DOC_TYPES[0]
        return GenerationContext(
            sections=self.load_document_sections(project_id, TECH_DOC_TYPE),
            project_id=project_id,
            project_name=self._project_name(project_id),
            buyer_name=self._buyer_name(project_id),
            requirements=self.load_requirements(project_id, include_placeholders=False),
            scoring_items=self.scoring_items(project_id),
            risks=self._risks.get(project_id, []),
            output_dir=DEFAULT_OUTPUT_DIR,
            version=version if version is not None else self._next_version(project_id, doc),
            blind_mode=self.is_blind(project_id),                   # FR-057：暗标生成
            extra={"outline": self.load_outline(project_id, doc),   # FR-050：按编辑后大纲生成
                   "cancel_check": None},                          # FR-054：取消检查点（调用方注入）
        )

    def scoring_items(self, project_id: str) -> list[ScoringItem]:
        """评分项（内存缓存 → 回退数据库），供生成上下文与**评分点覆盖校验**共用。"""
        cached = self._scoring.get(project_id)
        if cached:
            return list(cached)
        items: list[ScoringItem] = []
        for row in self.db.query(
                "SELECT section_name, max_score, scoring_factors, source_text "
                "FROM scoring_criteria WHERE project_id = ? ORDER BY id", (project_id,)):
            try:
                factors = json.loads(row["scoring_factors"] or "[]")
            except json.JSONDecodeError:
                factors = []
            items.append(ScoringItem(
                section_name=row["section_name"] or "",
                max_score=float(row["max_score"] or 0),
                scoring_factors=list(factors) if isinstance(factors, list) else [],
                source_text=row["source_text"] or "",
            ))
        return items

    # ------------------------------------------------------------------ #
    # 大纲编辑（FR-050 / D61，批次 3-1）
    # ------------------------------------------------------------------ #
    def default_outline(self, doc_type: str = TECH_DOC_TYPE) -> list[dict]:
        """默认大纲（模板/内置结构）→ 扁平条目，供前端首次展示与"恢复默认"。"""
        from src.generator.outline_generator import OutlineGenerator, nodes_to_items

        nodes = OutlineGenerator(self.config, self.llm_router, self.prompts).generate(
            [], doc_type=doc_type)
        return nodes_to_items(nodes)

    def load_outline(self, project_id: str, doc_type: str = TECH_DOC_TYPE) -> list[dict]:
        """**有效大纲**：项目自定义优先，否则默认模板（返回值即生成时实际使用的结构）。"""
        custom = self.db.get_project_outline(project_id)
        if custom:
            return custom
        return self.default_outline(doc_type)

    def outline_source(self, project_id: str) -> str:
        """大纲来源（供页面如实标注）：``custom`` / ``default``。"""
        return "custom" if self.db.get_project_outline(project_id) else "default"

    def save_outline(self, project_id: str, items: list[dict],
                     doc_type: str = TECH_DOC_TYPE) -> int:
        """保存项目自定义大纲（校验后落库）。

        校验：标题非空、层级 1~3、至少 1 个条目；空标题行被剔除（不产生"未命名章节"）。
        """
        from src.generator.outline_generator import items_to_nodes, nodes_to_items

        cleaned = nodes_to_items(items_to_nodes(items or []))
        if not cleaned:
            raise ValueError("大纲不能为空（至少保留一个章节标题）")
        self.db.save_project_outline(project_id, cleaned, doc_type=doc_type)
        self.db.log_operation("edit_outline", project_id=project_id,
                              detail=f"{doc_type} 共 {len(cleaned)} 个章节条目")
        logger.info("大纲已保存: project_id={} 条目={}", project_id, len(cleaned))
        return len(cleaned)

    def reset_outline(self, project_id: str) -> int:
        """恢复默认大纲（删除项目自定义大纲；**不改全局模板文件**）。"""
        removed = self.db.delete_project_outline(project_id)
        if removed:
            self.db.log_operation("reset_outline", project_id=project_id,
                                  detail="恢复默认大纲")
        return removed

    # ------------------------------------------------------------------ #
    # 评分点覆盖校验（FR-051，批次 3-1，零 LLM）
    # ------------------------------------------------------------------ #
    def scoring_coverage(self, project_id: str, doc_type: str | None = None) -> dict[str, Any]:
        """检查"每个评分点在正文里有没有承接"。

        数据来源：`scoring_criteria`（评分项）+ `bid_sections`（已落库章节，含人工修改）。
        ``doc_type`` 为空时校验**全部已生成文档**（通常只看技术标即可，但如实给全量）。
        """
        from src.checker.scoring_coverage import ScoringCoverageChecker

        if doc_type:
            sections = self.load_document_sections(project_id, doc_type)
        else:
            sections = []
            for saved_doc in self.generated_doc_types(project_id):
                sections.extend(self.load_document_sections(project_id, saved_doc))
        report = ScoringCoverageChecker().check(self.scoring_items(project_id), sections)
        payload = report.to_dict()
        payload["checked_sections"] = len(sections)
        payload["doc_type"] = doc_type or "（全部已生成文档）"
        self.db.log_operation(
            "scoring_coverage", project_id=project_id,
            detail=(f"{payload['doc_type']}：{report.total_items} 项，"
                    f"覆盖 {report.covered}/疑似 {report.partial}/未覆盖 {report.missing}，"
                    f"分值覆盖率 {report.coverage_rate}%"))
        return payload

    def document_status(self, project_id: str) -> list[dict[str, Any]]:
        """每个文档**最新版本**的状态总览（页 2 / 页 5 共用）。

        字段：编号、名称、版本、状态、字数、章节数、人工修改章节数、失败章节数、
        重生成章节数、输出文件与是否存在、错误信息。
        """
        names = self._doc_type_names()
        overview: list[dict[str, Any]] = []
        for row in self.db.latest_document_rows(project_id):
            doc_type = row["doc_type"]
            counts = self.db.count_sections_by_status(project_id, doc_type)
            path = row["output_file"] or ""
            overview.append({
                "doc_type": doc_type,
                "name": names.get(doc_type, doc_type),
                "version": int(row["version"] or 1),
                "status": row["status"],
                "word_count": int(row["word_count"] or 0),
                "sections_count": int(row["sections_count"] or 0),
                "edited_sections": self.db.count_edited_sections(project_id, doc_type),
                "failed_sections": counts.get(SECTION_FAILED, 0),
                "regenerated_sections": counts.get(SECTION_REGENERATED, 0),
                "output_file": path,
                "output_exists": bool(path) and Path(path).exists(),
                "error": row["error_message"] or "",
            })
        return overview

    def sections_needing_attention(self, project_id: str,
                                   doc_type: str | None = None) -> list[dict[str, Any]]:
        """需要人工处理的章节清单。

        三类问题（可同时命中，``issues`` 列出全部）：

        1. **生成失败**（``gen_status=failed``）；
        2. **疑似过程性说明**（实证 #28）：正文出现"由于未提供…无法生成"这类**废内容**——
           它不报错、状态仍是 ok，却是整段不能用的话，**必须能被查出来**；
        3. **正文偏薄**（低于 ``generation.section_min_words``，属提示）。

        期望字数取配置 ``generation.section_min_words``（FR-052），配置缺失时回退默认阈值。
        """
        min_words = int(getattr(self.config.generation, "section_min_words", 0)
                        or SECTION_THIN_THRESHOLD)
        target_words = int(getattr(self.config.generation, "section_target_words", 0) or 0)
        rows = self.db.list_problem_sections(project_id, doc_type, max_chars=min_words,
                                            markers=META_COMMENTARY_MARKERS)
        out: list[dict[str, Any]] = []
        for row in rows:
            failed = (row["gen_status"] or "ok") == SECTION_FAILED
            chars = int(row["chars"] or 0)
            preview = row["preview"] or ""
            meta_hit = next((marker for marker in META_COMMENTARY_MARKERS
                             if marker in preview), "")
            evidence = " ".join(preview.split())[:120]
            # 标记词可能出现在预览窗口之外（实测：命中位置在正文中段）——
            # 此时回读全文再定位，避免页面出现无用的"需人工确认"。
            if not meta_hit and not failed and chars >= min_words:
                full = self.db.query_one(
                    "SELECT content FROM bid_sections WHERE id = ?", (row["id"],))
                content = (full["content"] if full else "") or ""
                meta_hit = next((marker for marker in META_COMMENTARY_MARKERS
                                 if marker in content), "")
                if meta_hit:
                    position = content.find(meta_hit)
                    start = max(0, position - 40)
                    evidence = "…" + " ".join(
                        content[start:position + 80].split()) + "…"
            issues: list[str] = []
            if failed:
                issues.append("生成失败，正文为占位提示")
            if meta_hit:
                issues.append(
                    f"疑似**过程性说明**（命中“{meta_hit}”）——本章正文很可能是"
                    "“信息不足/无法生成”之类的说明文字，需重写为正式方案内容")
            if not failed and chars < min_words:
                issues.append(f"正文偏薄（{chars} 字 < 期望 {min_words} 字），建议补充内容")
            if not issues:                  # 只剩"长得够长但命中标记"这一种可能
                issues.append("疑似过程性说明（回读全文复核未定位到具体标记，请人工确认）")
            out.append({
                "section_id": row["id"],
                "doc_type": row["doc_type"],
                "title": row["title"] or "（无标题章节）",
                "level": int(row["level"] or 1),
                "gen_status": row["gen_status"] or "ok",
                "chars": chars,
                "target_words": target_words,
                "min_words": min_words,
                "edited_by_human": bool(row["edited_by_human"]),
                "issue": "；".join(issues),
                "issues": issues,
                "meta_hit": meta_hit,
                "preview": evidence,
                "meta_evidence": evidence,
                "severity": "error" if failed else "warning",
            })
        return out

    def supports_section_regen(self, doc_type: str) -> bool:
        """该文档是否支持单章重生成（逐章生成的文档为 True）。"""
        try:
            return bool(getattr(self.factory.create(doc_type), "supports_section_regen", False))
        except Exception:  # noqa: BLE001 - 类型未注册等异常一律按"不支持"处理
            return False

    def regenerate_section(self, project_id: str, section_id: str,
                           note: str = "",
                           cancel_check: Callable[[], bool] | None = None) -> BidSection:
        """**单章重新生成**（不重跑整篇文档）。

        - 复用原章节的标题与层级，并按**最新需求**重新映射该章应响应的需求点；
        - 重新检索知识库并注入 Prompt（与首次生成同一套逻辑）；
        - 结果直接落库（``gen_status='regenerated'``，不置人工标记），
          页面点「重新导出 Word」即可进入成品。

        ``note``：人工补充要求，如"补上 99.99% 可用性承诺"。
        """
        row = self.db.query_one("SELECT * FROM bid_sections WHERE id = ?", (section_id,))
        if row is None:
            raise ValueError(f"章节不存在：{section_id}")
        doc_type = row["doc_type"]
        generator = self.factory.create(doc_type)
        if not getattr(generator, "supports_section_regen", False):
            raise ValueError(
                f"{self._doc_type_names().get(doc_type, doc_type)} 不支持单章重生成，"
                f"请使用「重新生成该文档」")
        # FR-056：重生成会覆盖原稿（含人工修改过的版本）→ 先留快照
        self.db.snapshot_bid_section(section_id, source="regen")
        generator._citations = []                    # 引用独立采集（与首次生成一致）
        generator._rag_degraded = False
        generator._example_excluded = 0              # C24：示例数据排除计数独立

        started = time.time()
        usage_before = self.llm_usage()
        context = self.build_generation_context(project_id, doc_type,
                                                version=int(row["version"] or 1))
        context.extra["cancel_check"] = cancel_check      # FR-054：单章重生成也可取消
        section = BidSection(
            section_id=section_id, title=row["title"] or "",
            level=int(row["level"] or 1), content=row["content"] or "",
        )
        regenerated = generator.regenerate_section(context, section, note=note)
        changed = self.db.update_bid_section(
            section_id, regenerated.content, title=regenerated.title or None,
            gen_status=regenerated.gen_status, edited_by_human=False,
            kb_citations=list(generator._citations),
        )
        self._sections.pop(project_id, None)         # 内存缓存失效，以库为准
        usage = _usage_delta(usage_before, self.llm_usage())
        self.db.log_operation(
            "regenerate_section", project_id=project_id,
            detail=(f"{doc_type}「{row['title']}」→ {len(regenerated.content)} 字"
                    + (f"（补充要求：{note}）" if note else "")
                    + f"；token {usage['total_tokens']}"),
            duration_sec=round(time.time() - started, 2),
            status="success" if regenerated.gen_status != SECTION_FAILED else "failed",
            error_msg=None if regenerated.gen_status != SECTION_FAILED else "单章重生成失败",
        )
        logger.info("单章重生成完成: {}（{} 字，状态 {}，更新 {} 行）",
                    section_id, len(regenerated.content), regenerated.gen_status, changed)
        if changed:
            self._trim_history(project_id)
        return regenerated

    # ------------------------------------------------------------------ #
    # 章节版本历史与回滚（FR-056，批次 4-1）
    #   背景：`bid_sections` 是覆盖式更新——人工修改、单章重生成、整篇重生成都会
    #   盖掉原稿，**误改不可恢复**（第三轮 §12.1 判定为隐患，当时漏排批次）。
    #   这里只做"看得见 + 退得回"：快照留痕、差异对比、一键回滚（零 LLM）。
    # ------------------------------------------------------------------ #
    def section_history(self, section_id: str, limit: int = 50) -> list[dict[str, Any]]:
        """章节历史快照清单（新的在前），含来源、字数与片段预览。"""
        history: list[dict[str, Any]] = []
        for row in self.db.list_section_versions(section_id, limit=limit):
            source = row["source"] or "edit"
            history.append({
                "version_id": int(row["id"]),
                "revision": int(row["revision"]),
                "title": row["title"] or "",
                "level": int(row["level"] or 1),
                "chars": int(row["chars"] or 0),
                "gen_status": row["gen_status"] or "ok",
                "edited_by_human": bool(row["edited_by_human"]),
                "source": source,
                "source_label": SECTION_SOURCE_LABELS.get(source, source),
                "created_at": row["created_at"],
                "preview": " ".join((row["preview"] or "").split()),
            })
        return history

    def section_version_count(self, project_id: str | None = None) -> int:
        """快照总条数（页面提示"历史占用"，也用于确认回滚/清理是否生效）。"""
        return self.db.count_section_versions(project_id)

    def section_diff(self, section_id: str, version_id: int | None = None) -> dict[str, Any]:
        """**快照 ↔ 当前正文**的行级差异（不传 ``version_id`` 时取最近一条快照）。

        用途：回滚前先看清"要退回的版本与现在的差别"，避免越改越乱。
        """
        from src.generator.section_history import diff_text

        rows = self.db.list_section_versions(section_id, limit=1) if version_id is None else []
        if version_id is None:
            if not rows:
                return {"available": False, "reason": "该章节还没有历史快照"}
            version_id = int(rows[0]["id"])
        snapshot = self.db.get_section_version(int(version_id))
        if snapshot is None:
            return {"available": False, "reason": f"快照不存在：{version_id}"}
        current = self.db.query_one(
            "SELECT content FROM bid_sections WHERE id = ?", (snapshot["section_id"],))
        if current is None:
            return {"available": False, "reason": "章节已不存在（可能已被删除或整篇重新生成）"}
        payload = diff_text(snapshot["content"] or "", current["content"] or "")
        payload.update({
            "available": True,
            "section_id": snapshot["section_id"],
            "version_id": int(snapshot["id"]),
            "revision": int(snapshot["revision"]),
            "source_label": SECTION_SOURCE_LABELS.get(snapshot["source"] or "edit",
                                                     snapshot["source"] or "edit"),
            "created_at": snapshot["created_at"],
        })
        return payload

    def rollback_section(self, version_id: int) -> dict[str, Any]:
        """把章节回滚到指定快照（回滚前先把当前稿另存一份，回滚本身可撤销）。"""
        result = self.db.restore_bid_section(int(version_id))
        self._sections.pop(result["project_id"], None)      # 内存缓存失效，以库为准
        self.db.log_operation(
            "rollback_section", project_id=result["project_id"],
            detail=(f"{result['doc_type']} {result['section_id']} 回滚到第 "
                    f"{result['revision']} 版（{result['chars']} 字）"
                    + (f"，当前稿已留档（快照 {result['kept_snapshot_id']}）"
                       if result["kept_snapshot_id"] else "")))
        logger.info("章节回滚完成: {} → 第 {} 版（{} 字）",
                    result["section_id"], result["revision"], result["chars"])
        self._trim_history(result["project_id"])
        return result

    def purge_section_history(self, project_id: str | None = None) -> int:
        """按配置裁剪历史快照（``generation.section_history_keep``，0 = 不裁剪）。"""
        keep = int(getattr(self.config.generation, "section_history_keep", 20) or 0)
        removed = self.db.purge_section_versions(keep=keep, project_id=project_id)
        if removed:
            logger.info("章节历史裁剪：保留每章 {} 条，清理 {} 条", keep, removed)
        return removed

    def _trim_history(self, project_id: str) -> None:
        """写路径尾部的历史快照自动裁剪（5-1a，D72）。

        **实证级教训**：``purge_section_history`` 此前只有测试在调——配置
        ``section_history_keep: 20`` 形同虚设、快照随编辑无限增长，
        与实证 #26"参数传了但没人用"同款（写好了没挂接）。现在四个写路径
        （人工保存 / 单章重生成 / 整篇落库 / 回滚）尾部统一挂接；
        裁剪失败只告警，不影响主流程。
        """
        try:
            self.purge_section_history(project_id)
        except Exception as exc:  # noqa: BLE001 - 裁剪失败不应阻断写入主流程
            logger.warning("章节历史自动裁剪失败（不影响主流程）: {}", exc)

    # ------------------------------------------------------------------ #
    # 评分缺口 → 一键补章（FR-058，批次 4-1）
    #   FR-051 只到"报告缺口"——发现 ≠ 修复，中间靠人工搬运。
    #   这里把"未覆盖的评分点"直接接上"生成动作"，复用已有的单章生成能力（不新增模型能力）。
    # ------------------------------------------------------------------ #
    def scoring_gaps(self, project_id: str, doc_type: str = TECH_DOC_TYPE) -> list[dict[str, Any]]:
        """可直接补章的评分缺口（未覆盖 + 疑似覆盖，按分值从大到小）。"""
        report = self.scoring_coverage(project_id, doc_type)
        gaps = [item for item in report["items"] if item["status"] in ("missing", "partial")]
        return sorted(gaps, key=lambda item: -float(item.get("max_score") or 0))

    def fill_scoring_gap(self, project_id: str, section_name: str, note: str = "",
                         doc_type: str = TECH_DOC_TYPE,
                         cancel_check: Callable[[], bool] | None = None) -> dict[str, Any]:
        """为一个评分点**补一个章节并生成**（FR-058）。

        步骤：① 校验评分项存在且未重复补章；② 用该文档的生成器写这一章
        （同一套需求映射 + RAG 检索 + Prompt）；③ 作为**新章节**落库（不改动已有章节）；
        ④ 该章同步写入项目大纲（保持"大纲 = 章节"一致）；⑤ 重新计算覆盖率并回传前后对比。

        ``note``：补充要求；缺省自动带上评分要点。
        """
        target = next((item for item in self.scoring_items(project_id)
                       if item.section_name == section_name), None)
        if target is None:
            raise ValueError(f"评分项不存在：{section_name}")
        existing = self.load_document_sections(project_id, doc_type)
        if any((section.title or "").strip() == section_name.strip() for section in existing):
            raise ValueError(f"已有同名章节「{section_name}」，如需修改请用单章重新生成")

        generator = self.factory.create(doc_type)
        if not getattr(generator, "supports_section_regen", False):
            raise ValueError(
                f"{self._doc_type_names().get(doc_type, doc_type)} 不支持逐章生成，无法按评分点补章")

        before = self.scoring_coverage(project_id, doc_type)
        version = self._next_version(project_id, doc_type)
        context = self.build_generation_context(project_id, doc_type, version=version)
        context.extra["cancel_check"] = cancel_check
        if not note:
            factors = "；".join(target.scoring_factors or []) or "（原文未给出评分要素）"
            note = (f"本章为**补充响应评分项**「{section_name}」（{target.max_score} 分）而新增，"
                    f"必须覆盖评分要素：{factors}")
        generator._citations = []
        generator._rag_degraded = False
        generator._example_excluded = 0              # C24：示例数据排除计数独立
        shell = BidSection(section_id="", title=section_name, level=1, content="")
        started = time.time()
        usage_before = self.llm_usage()
        written = generator.regenerate_section(context, shell, note=note)
        section_id = self.db.insert_bid_section(
            project_id, doc_type, version, title=written.title or section_name,
            level=int(written.level or 1), content=written.content or "",
            gen_status=written.gen_status,
            responding_req_ids=list(written.responding_req_ids or []),
            kb_citations=list(generator._citations or []))
        self._sections.pop(project_id, None)

        outline_updated = self._append_outline_item(project_id, written.title or section_name,
                                                   doc_type)
        after = self.scoring_coverage(project_id, doc_type)
        usage = _usage_delta(usage_before, self.llm_usage())
        self.db.log_operation(
            "fill_scoring_gap", project_id=project_id,
            detail=(f"{doc_type} 补章「{written.title}」{len(written.content or '')} 字"
                    f"（分值覆盖率 {before['coverage_rate']}% → {after['coverage_rate']}%）；"
                    f"token {usage['total_tokens']}"),
            duration_sec=round(time.time() - started, 2),
            status="success" if written.gen_status != SECTION_FAILED else "failed",
            error_msg=None if written.gen_status != SECTION_FAILED else "补章生成失败",
        )
        logger.info("评分缺口补章完成: {}「{}」（{} 字，覆盖率 {}% → {}%）",
                    project_id, written.title, len(written.content or ""),
                    before["coverage_rate"], after["coverage_rate"])
        return {
            "section_id": section_id,
            "title": written.title or section_name,
            "chars": len(written.content or ""),
            "gen_status": written.gen_status,
            "outline_updated": outline_updated,
            "coverage_before": {"rate": before["coverage_rate"], "missing": before["missing"]},
            "coverage_after": {"rate": after["coverage_rate"], "missing": after["missing"]},
            "usage": usage,
        }

    def _append_outline_item(self, project_id: str, title: str,
                             doc_type: str = TECH_DOC_TYPE) -> bool:
        """把补章写入项目大纲（插在"附件"之前；无附件则追加）。

        大纲与章节必须一致：否则下次整篇重生成时，这一章会**消失**。
        """
        items = list(self.load_outline(project_id, doc_type) or [])
        if any((item.get("title") or "").strip() == title.strip() for item in items):
            return False
        entry = {"title": title, "level": 1}
        insert_at = len(items)
        for index, item in enumerate(items):
            if "附件" in str(item.get("title") or ""):
                insert_at = index
                break
        items.insert(insert_at, entry)
        self.save_outline(project_id, items, doc_type)
        logger.info("补章已写入项目大纲: {}（位置 {}）", title, insert_at + 1)
        return True

    # ------------------------------------------------------------------ #
    # 暗标（FR-057，批次 4-1）
    #   此前只有"暗标自查（C25/FR-040）"——**能检出亮标风险，却不能按暗标要求产出**。
    #   这里补齐产出侧：生成不注入公司资料（Prompt 约束）+ 导出清空文档属性，
    #   并用自查器对导出结果**反向验收**（检出 → 修复 → 再验）。
    # ------------------------------------------------------------------ #
    def is_blind(self, project_id: str) -> bool:
        """项目是否处于暗标模式（项目设置优先，未设置时取配置默认）。"""
        row = self.db.get_project(project_id) if project_id else None
        if row is not None and "blind_mode" in row.keys() and row["blind_mode"] is not None:
            return bool(row["blind_mode"])
        return bool(getattr(self.config.blinding, "default_mode", False))

    def set_blind_mode(self, project_id: str, enabled: bool) -> None:
        """切换项目暗标模式（只改设置，不改已生成内容）。"""
        self.db.set_project_blind_mode(project_id, enabled)
        self.db.log_operation("set_blind_mode", project_id=project_id,
                              detail="暗标模式：" + ("开启" if enabled else "关闭"))
        logger.info("暗标模式{}: {}", "已开启" if enabled else "已关闭", project_id)

    def blind_company_names(self) -> list[str]:
        """暗标自查比对的投标人公司名（来自配置 ``blinding.company_names``）。"""
        return [str(n).strip() for n in (getattr(self.config.blinding, "company_names", []) or [])
                if str(n).strip()]

    def blind_summary(self, project_id: str) -> dict[str, Any]:
        """暗标状态摘要（页面提示用）：开关、适用文档、公司名是否已配置。"""
        blinding = self.config.blinding
        names = self.blind_company_names()
        return {
            "enabled": self.is_blind(project_id),
            "company_names": names,
            "names_configured": bool(names),
            "exclude_docs": list(getattr(blinding, "exclude_docs", []) or []),
            "exclude_names": [self._doc_type_names().get(doc, doc)
                              for doc in (getattr(blinding, "exclude_docs", []) or [])],
        }

    def blind_check(self, project_id: str, doc_type: str | None = None) -> dict[str, Any]:
        """暗标自查（对**已导出文件**）：返回逐文件的亮标风险报告。

        ``doc_type`` 为空时检查该项目全部已导出产物（含合并后的分册标书）。
        """
        from src.checker.dark_bid_checker import DarkBidChecker

        paths: list[Path] = []
        if doc_type:
            path = self.latest_document_path(project_id, doc_type)
            if path:
                paths.append(Path(path))
        else:
            for row in self.db.latest_document_rows(project_id):
                if row["output_file"]:
                    paths.append(Path(row["output_file"]))
            target_dir = DEFAULT_OUTPUT_DIR / project_id
            if target_dir.is_dir():
                paths.extend(sorted(target_dir.glob("标书_*.docx")))
        unique = [p for p in dict.fromkeys(paths) if p.exists()]

        names = self.blind_company_names()
        checker = DarkBidChecker()
        reports: list[dict[str, Any]] = []
        critical = 0
        for path in unique:
            report = checker.check(path, names)
            payload = report.to_dict()
            payload["file"] = path.name
            critical += sum(1 for finding in payload["findings"]
                            if finding["severity"] == "critical")
            reports.append(payload)
        result = {
            "checked_files": len(unique),
            "critical_count": critical,
            "passed": critical == 0 and bool(unique),
            #: 是否是**完整比对**（配了公司名才算）：未配置时"通过"只代表
            #: 没检出元数据/隐藏文字风险，**公司名那一层根本没查**——页面必须区分展示
            "complete": bool(names) and bool(unique),
            "names_configured": bool(names),
            "company_names": names,
            "reports": reports,
            "hint": ("" if names else
                     "未配置 blinding.company_names（投标人公司名）→ **无法自动比对公司名**，"
                     "只能检出元数据/隐藏文字风险；请在 config.yaml 填写后重跑"),
        }
        self.db.log_operation(
            "blind_check", project_id=project_id,
            detail=(f"检查 {len(unique)} 个文件，critical {critical} 条"
                    + ("" if names else "（未配置公司名，比对不完整）")),
            status="success" if result["passed"] else "failed")
        return result

    # ------------------------------------------------------------------ #
    # 磁盘卫生与备份（FR-059，批次 4-2）
    # ------------------------------------------------------------------ #
    def output_orphans(self) -> list[dict[str, Any]]:
        """列出**无项目归属**的产物目录（项目已删但目录残留 → 纯垃圾）。

        实测（2026-09-17）：75 个产物目录里 65 个是孤立的（84 个文件）——
        早期删除不清文件 + 演示生成残留，靠人记是记不住的，故做成自检入口。
        """
        known = {row["id"] for row in self.db.query("SELECT id FROM projects")}
        orphans: list[dict[str, Any]] = []
        if not DEFAULT_OUTPUT_DIR.is_dir():
            return orphans
        for directory in sorted(DEFAULT_OUTPUT_DIR.iterdir()):
            if not directory.is_dir() or directory.name in known:
                continue
            files, size = _dir_stats(directory)
            orphans.append({
                "name": directory.name,
                "path": str(directory),
                "files": files,
                "bytes": size,
                "samples": [p.name for p in sorted(directory.iterdir())][:3],
            })
        return orphans

    def cleanup_output_orphans(self, names: list[str] | None = None) -> dict[str, Any]:
        """清理孤立产物目录（``names=None`` 表示全部；安全约束见 ``_remove_output_dir``）。"""
        orphans = self.output_orphans()
        targets = [item for item in orphans
                   if names is None or item["name"] in set(names)]
        files = size = 0
        for item in targets:
            removed_files, removed_bytes = _remove_output_dir(Path(item["path"]))
            files += removed_files
            size += removed_bytes
        if targets:
            self.db.log_operation(
                "cleanup_orphans", detail=(f"清理孤立产物目录 {len(targets)} 个，"
                                           f"文件 {files} 个/{size // 1024}KB"),
                status="success")
            logger.info("孤立产物清理完成：{} 个目录，{} 个文件", len(targets), files)
        return {"directories": len(targets), "files": files, "bytes": size,
                "names": [item["name"] for item in targets]}

    def backup_database(self, retain: int = 10) -> dict[str, Any]:
        """备份数据库（SQLite 在线备份 API，WAL 下也安全），并按 ``retain`` 清理旧备份。"""
        import sqlite3

        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path = BACKUP_DIR / f"bidcraft_{stamp}.db"
        destination = sqlite3.connect(str(path))
        try:
            self.db.conn.backup(destination)        # 在线备份：不用停服务、不受 WAL 影响
        finally:
            destination.close()
        removed = self._prune_backups(retain)
        payload = {"path": str(path), "bytes": path.stat().st_size,
                   "pruned": removed, "retain": int(retain)}
        self.db.log_operation(
            "backup_db", detail=(f"{path.name}（{payload['bytes'] // 1024}KB）"
                                 + (f"，清理旧备份 {removed} 个" if removed else "")),
            status="success")
        logger.info("数据库备份完成: {}（{}KB，清理 {} 个旧备份）",
                    path.name, payload["bytes"] // 1024, removed)
        return payload

    @staticmethod
    def _prune_backups(retain: int) -> int:
        """只保留最新 ``retain`` 个备份（``retain<=0`` 表示不清理）。"""
        if retain <= 0 or not BACKUP_DIR.is_dir():
            return 0
        backups = sorted(BACKUP_DIR.glob("bidcraft_*.db"),
                         key=lambda p: p.stat().st_mtime, reverse=True)
        removed = 0
        for stale in backups[retain:]:
            try:
                stale.unlink()
                removed += 1
            except OSError as exc:                  # noqa: PERF203
                logger.warning("删除旧备份失败: {} ({})", stale, exc)
        return removed

    def list_database_backups(self) -> list[dict[str, Any]]:
        """列出已有备份（新的在前），供页面查看与确认"上次备份是什么时候"。"""
        if not BACKUP_DIR.is_dir():
            return []
        items = sorted(BACKUP_DIR.glob("bidcraft_*.db"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
        return [{"name": path.name, "path": str(path),
                 "bytes": path.stat().st_size,
                 "created_at": time.strftime("%Y-%m-%d %H:%M:%S",
                                             time.localtime(path.stat().st_mtime))}
                for path in items]

    # ------------------------------------------------------------------ #
    # 错别字与用字规范（FR-061 / 候选 C26，批次 4-3）
    # ------------------------------------------------------------------ #
    def typo_report(self, project_id: str, doc_type: str | None = TECH_DOC_TYPE,
                    extra_sections: list[BidSection] | None = None) -> dict[str, Any]:
        """错别字与用字规范检查（词表驱动，零 LLM）。

        ``doc_type=None`` 时检查**全部已生成文档**的章节（一册标书里任何一处错字都算）。
        """
        from src.checker.typo_checker import TypoChecker

        if extra_sections is not None:
            sections = extra_sections
        elif doc_type:
            sections = self.load_document_sections(project_id, doc_type)
        else:
            sections = []
            for saved_doc in self.generated_doc_types(project_id):
                sections.extend(self.load_document_sections(project_id, saved_doc))
        report = TypoChecker(self.config).check(sections)
        payload = report.to_dict()
        payload["doc_type"] = doc_type or "（全部已生成文档）"
        self.db.log_operation(
            "typo_check", project_id=project_id,
            detail=(f"{payload['doc_type']}：{report.checked_sections} 章，"
                    f"命中 {payload['total']} 处（{payload['by_severity']}），"
                    f"词表 {report.dict_entries} 条"))
        return payload

    # ------------------------------------------------------------------ #
    # 查重与原创性检查（FR-016，2026-09-17）
    #   此前系统完全没有查重能力——"技术标大段照抄素材/其他标书"这类风险
    #   只能靠人工通读发现。这里用确定性算法（字符 4-gram + Jaccard）补上。
    # ------------------------------------------------------------------ #
    def duplication_report(self, project_id: str, doc_type: str | None = TECH_DOC_TYPE,
                           include_kb: bool = True) -> dict[str, Any]:
        """查重与原创性检查（零 LLM）。

        ``doc_type=None`` 时检查**全部已生成文档**（跨文档重复也应被发现）。
        ``include_kb=True`` 时同时与知识库**素材/历史标书**比对
        （示例数据不参与比对——不能拿示例当"被抄对象"）。
        """
        from src.checker.duplication_checker import DuplicationChecker

        if doc_type:
            sections = self.load_document_sections(project_id, doc_type)
        else:
            sections = []
            for saved_doc in self.generated_doc_types(project_id):
                sections.extend(self.load_document_sections(project_id, saved_doc))
        external = self._knowledge_texts() if include_kb else []
        report = DuplicationChecker(self.config).check(sections, external_texts=external)
        payload = report.to_dict()
        payload["doc_type"] = doc_type or "（全部已生成文档）"
        payload["kb_texts"] = len(external)
        self.db.log_operation(
            "duplication_check", project_id=project_id,
            detail=(f"{payload['doc_type']}：{report.checked_paragraphs} 段，"
                    f"命中 {payload['total']} 处，重复率 {payload['duplicate_ratio']}%"
                    f"（外部比对文本 {len(external)} 条）"))
        return payload

    def _knowledge_texts(self, limit: int = 200) -> list[dict]:
        """取知识库素材/历史标书文本（**排除示例数据**）供查重比对。"""
        texts: list[dict] = []
        root = PROJECT_ROOT / "knowledge_base"
        for kb_id in ("material", "project"):
            directory = root / kb_id
            if not directory.is_dir():
                continue
            for path in sorted(directory.rglob("*")):
                if not path.is_file() or path.name.startswith("."):
                    continue
                try:
                    documents = self.ingestor.build_documents(kb_id, path, doc_type=path.stem)
                except Exception as exc:  # noqa: BLE001 - 单个文件解析失败不影响查重
                    logger.warning("查重取样跳过 {}：{}", path.name, exc)
                    continue
                for doc in documents or []:
                    if doc["metadata"].get("is_example"):
                        continue
                    texts.append({"source": doc["metadata"].get("source_file") or path.name,
                                  "text": doc["text"]})
                    if len(texts) >= limit:
                        return texts
        return texts

    # ------------------------------------------------------------------ #
    # 投标结果反馈学习（FR-017，最小闭环 + C31 优质章节回流）
    #   定位说清（避免夸大）：这是**标记式/计数式**闭环，不做模型训练——
    #   记录结果 → 把中标项目的章节回流到"项目案例库" → 检索时对回流内容加权，
    #   让"曾经中标的写法"在下次生成时更可能被参考到。
    # ------------------------------------------------------------------ #
    def record_bid_result(self, project_id: str, result: str, score: float | None = None,
                         feedback: str = "", harvest: bool = True) -> dict[str, Any]:
        """记录投标结果（``won`` / ``lost``）；中标时可选**自动回流**优质章节。"""
        if result not in ("won", "lost"):
            raise ValueError("投标结果只能是 won / lost")
        row_id = self.db.insert_bid_result(project_id, result, score, feedback)
        harvested = 0
        if result == "won" and harvest:
            harvested = self.harvest_won_sections(project_id)
        self.db.log_operation(
            "record_bid_result", project_id=project_id,
            detail=(f"结果={result}｜得分={score if score is not None else '未填'}"
                    f"｜回流章节 {harvested} 条"
                    + (f"｜反馈：{feedback[:60]}" if feedback else "")))
        logger.info("投标结果已记录: {} → {}（回流 {} 条章节）", project_id, result, harvested)
        return {"id": row_id, "result": result, "harvested_sections": harvested}

    def harvest_won_sections(self, project_id: str, doc_type: str = TECH_DOC_TYPE,
                             only_edited: bool = False) -> int:
        """把中标项目的章节**回流**到"项目案例库"（C31/FR-017）。

        ``only_edited=True`` 时只回流**人工修改过**的章节（人工打磨过的一般质量更高）。
        回流条目带 ``from_won_bid`` 标记 → 检索时加权（``knowledge.won_bid_boost``）。
        """
        rows = self.db.get_bid_sections(project_id, doc_type)
        project_name = self._project_name(project_id)
        documents: list[dict] = []
        for index, row in enumerate(rows, start=1):
            if only_edited and not row["edited_by_human"]:
                continue
            content = (row["content"] or "").strip()
            if not content:
                continue
            documents.append({
                "id": f"won-{project_id}-{doc_type}-{index:03d}",
                "text": f"{row['title'] or ''}\n{content}",
                "metadata": {
                    "source_file": f"中标项目-{project_name}-{doc_type}.md",
                    "doc_type": "won_bid_section",
                    "section_title": row["title"] or "",
                    "from_won_bid": True,
                    "project_id": project_id,
                    "is_example": False,
                },
            })
        if not documents:
            return 0
        count = self.knowledge.ingest("project", documents)
        self.db.log_operation(
            "harvest_won_sections", project_id=project_id,
            detail=(f"{doc_type} 回流 {count} 条章节到项目案例库"
                    + ("（仅人工修改过的章节）" if only_edited else "")))
        logger.info("优质章节回流完成: {} → project 库 {} 条", project_id, count)
        return count

    def bid_result_history(self, project_id: str | None = None) -> list[dict[str, Any]]:
        """投标结果记录（新的在前；可传项目过滤）。"""
        if project_id:
            rows = self.db.query(
                "SELECT * FROM bid_results WHERE project_id = ? ORDER BY id DESC",
                (project_id,))
        else:
            rows = self.db.query("SELECT * FROM bid_results ORDER BY id DESC LIMIT 200")
        return [{"id": int(row["id"]), "project_id": row["project_id"],
                 "result": row["result"], "result_label": "✅ 中标" if row["result"] == "won"
                 else "❌ 未中标",
                 "score": row["score"], "feedback": row["feedback"] or "",
                 "recorded_at": row["recorded_at"]} for row in rows]

    def bid_result_stats(self) -> dict[str, Any]:
        """投标结果统计（供页面展示"这套系统陪跑过多少次"）。"""
        rows = self.db.query("SELECT result, COUNT(*) AS c FROM bid_results GROUP BY result")
        counts = {row["result"]: int(row["c"]) for row in rows}
        total = sum(counts.values())
        won = counts.get("won", 0)
        return {"total": total, "won": won, "lost": counts.get("lost", 0),
                "win_rate": round(won / total * 100, 2) if total else 0.0}

    # ------------------------------------------------------------------ #
    # 知识库数据状态（C24/FR-031 的可执行部分）：把"当前没有真实内容"显式化
    # ------------------------------------------------------------------ #
    def knowledge_data_status(self) -> dict[str, Any]:
        """扫描知识库数据状态（示例/真实/空），供页面与 CLI 如实提示。

        **这是 D35 口径的可执行落点**：结论只能用"功能验证通过"，
        因为企业/项目库当前是示例数据——页面必须把这件事说在明处。
        """
        from src.knowledge.data_status import scan_knowledge_data

        return scan_knowledge_data()

    def generation_settings(self, project_id: str | None = None) -> dict[str, Any]:
        """生成相关配置的可读快照（页 2 展示"用什么模型/并发/超时"，避免黑盒）。"""
        gen = self.config.generation
        llm = self.config.llm
        tier_status: dict[str, float] = {}
        getter = getattr(getattr(self.llm_router, "client", None), "tier_status", None)
        if callable(getter):
            try:
                tier_status = getter()
            except Exception:  # noqa: BLE001 - 自检信息不应影响页面
                tier_status = {}
        return {
            "workers": gen.workers,
            "doc_timeout_sec": gen.doc_timeout_sec,
            "fast_model": llm.models["fast"].model_name,
            "quality_model": llm.models["quality"].model_name,
            "base_url": llm.base_url,
            "gateway_fallback_to_fast": llm.gateway_fallback_to_fast,
            "gateway_cooldown_sec": llm.gateway_cooldown_sec,
            "tier_status": tier_status,
            "rag_last_degraded": self._rag_status.get(project_id) if project_id else None,
            # FR-057：暗标开关（页 2 生成前可见，避免"忘了切暗标"）
            "blind_mode": (self.is_blind(project_id) if project_id
                           else bool(getattr(self.config.blinding, "default_mode", False))),
            # FR-056：每章保留的历史快照条数（0 = 不裁剪）
            "section_history_keep": int(getattr(gen, "section_history_keep", 20) or 0),
            "section_versions": self.db.count_section_versions(project_id) if project_id else 0,
            # C24/FR-031：示例数据是否参与生成 + 知识库是否仍无真实资料
            #   （页 2 在**生成前**就能说明"这次生成会不会用到示例数据"）
            "exclude_example_data": bool(getattr(self.config.knowledge,
                                                 "exclude_example_data", True)),
            "knowledge_is_placeholder": bool(self.knowledge_data_status().get("is_placeholder")),
        }

    def llm_usage(self, reset: bool = False) -> dict[str, Any]:
        """累计 token 用量与（可选）估算费用（FR-055，页面"生成成本"用）。

        ``pricing`` 未配置时 ``cost_estimate`` 为 None——只统计 token，**不猜价格**。
        """
        client = getattr(self.llm_router, "client", None)
        getter = getattr(client, "usage_snapshot", None)
        if not callable(getter):
            return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
                    "calls": 0, "cost_estimate": None, "currency": "CNY",
                    "pricing_configured": False, "by_tier": {}}
        return getter(reset=reset)

    def probe_dependencies(self, timeout: int = 8) -> list[dict[str, Any]]:
        """探测三个模型端点（文本 / 多模态 / 向量）的可用性。

        生成高度依赖外部服务：端点不通时"引用为空""章节失败"都不是本系统的错。
        页 2 提供一键自检，把"配置 ≠ 服务端事实"的风险显式化（实证 #17 的教训）。
        """
        from src.validation.model_probe import probe_all

        return [result.to_dict() for result in probe_all(self.config, timeout=timeout)]

    def project_overview(self, project_id: str) -> dict[str, Any]:
        """项目影响面总览（删除前预览 / 详情页展示）：记录数 + 产物文件占用。"""
        usage = self.db.project_usage(project_id)
        files, size = _dir_stats(DEFAULT_OUTPUT_DIR / project_id)
        return {
            "usage": usage,
            "artifact_files": files,
            "artifact_bytes": size,
            "artifact_dir": str(DEFAULT_OUTPUT_DIR / project_id),
        }

    def delete_project(self, project_id: str, remove_files: bool = True) -> dict[str, Any]:
        """删除项目及其全部数据（可选连同产物文件）。

        - **级联清理**：需求/评分/生成任务/检查/章节/解析块/解析文档（单事务）；
        - **产物文件**：``remove_files=True`` 时删除 ``data/output/<project_id>/``；
        - **操作日志保留**：审计留痕不随项目删除而消失（该表无外键约束）。
        """
        project = self.db.get_project(project_id)
        if project is None:
            return {"deleted": False, "reason": f"项目不存在：{project_id}"}
        usage = self.db.project_usage(project_id)
        counts = self.db.delete_project(project_id)
        for cache in (self._documents, self._sections, self._scoring,
                      self._scoring_status, self._risks):
            cache.pop(project_id, None)
        files_removed = bytes_removed = 0
        if remove_files:
            files_removed, bytes_removed = _remove_output_dir(DEFAULT_OUTPUT_DIR / project_id)
        self.db.log_operation(
            "delete", project_id=None,
            detail=(f"删除项目 {project_id}（{project['name']}）｜记录 {counts.get('projects', 0)} 行"
                    f"｜级联 {sum(counts.values()) - counts.get('projects', 0)} 行"
                    f"｜产物文件 {files_removed} 个/{bytes_removed // 1024}KB"))
        logger.info("项目已删除: {}（级联 {} 行，产物文件 {} 个）",
                    project_id, sum(counts.values()), files_removed)
        return {"deleted": True, "counts": counts, "usage": usage,
                "files_removed": files_removed, "bytes_removed": bytes_removed}

    def update_section(self, section_id: str, content: str,
                       title: str | None = None) -> int:
        """人工修改章节正文（不重跑 LLM）；写入后需重新导出才会反映到 docx。

        FR-056：保存前先给旧内容留快照（内容未变则不重复留）——人工误改可回滚。
        """
        row = self.db.query_one(
            "SELECT project_id, doc_type FROM bid_sections WHERE id = ?", (section_id,))
        self.db.snapshot_bid_section(section_id, source="edit")
        changed = self.db.update_bid_section(section_id, content, title=title)
        if changed and row:
            self._sections.pop(row["project_id"], None)      # 内存缓存失效，读写以库为准
            self.db.log_operation("edit_section", project_id=row["project_id"],
                                  detail=f"{row['doc_type']} {section_id}")
            logger.info("章节人工修改已保存: {} ({})", section_id, row["doc_type"])
            self._trim_history(row["project_id"])
        return changed

    def reexport_document(self, project_id: str, doc_type: str) -> str:
        """按库中章节重新导出 docx（用于人工修改后再排版）。

        读取最新版本章节 → 复用原输出路径重新生成 Word（**不调用 LLM**）。
        """
        sections = self.load_document_sections(project_id, doc_type)
        if not sections:
            raise ValueError(f"{doc_type} 尚无已落库的章节，无法重新导出")
        row = self.db.query_one(
            "SELECT output_file FROM generation_tasks WHERE project_id = ? AND doc_type = ? "
            "ORDER BY version DESC LIMIT 1",
            (project_id, doc_type),
        )
        output_path = (row["output_file"] if row else None) or str(
            Path(DEFAULT_OUTPUT_DIR) / f"{project_id}_{doc_type}.docx")
        exporter = DocxExporter(self.config)
        path = exporter.export(
            sections=sections,
            project_name=self._project_name(project_id),
            output_path=output_path,
            subtitle=self._doc_type_names().get(doc_type, doc_type),
            anonymize=self.is_blind(project_id),        # FR-057：暗标导出清空文档属性
        )
        self.db.execute(
            "UPDATE generation_tasks SET output_file = ?, word_count = ?, "
            "sections_count = ?, completed_at = CURRENT_TIMESTAMP "
            "WHERE project_id = ? AND doc_type = ? AND version = "
            "(SELECT MAX(version) FROM generation_tasks WHERE project_id = ? AND doc_type = ?)",
            (str(path), sum(len(s.content or "") for s in sections), len(sections),
             project_id, doc_type, project_id, doc_type),
        )
        self.db.log_operation("reexport", project_id=project_id, detail=f"{doc_type} -> {path}")
        logger.info("重新导出完成: project_id={} doc_type={} -> {}", project_id, doc_type, path)
        if self.is_blind(project_id):
            # FR-057 反向验收：导出即自查——"改完再查一次"，风险必须清零才算改完
            report = self.blind_check(project_id, doc_type)
            self._blind_status[project_id] = report
            if not report["passed"]:
                logger.warning("暗标导出后自查：{} 个文件存在 {} 条 critical 风险，需人工处理",
                               report["checked_files"], report["critical_count"])
        return str(path)

    def blind_status(self, project_id: str) -> dict[str, Any] | None:
        """最近一次导出后的暗标自查结果（没有则 None）。"""
        return self._blind_status.get(project_id)

    # ------------------------------------------------------------------ #
    # 交付形态（FR-053，批次 3-2）：分册合并成"一本标书" + 产物打包
    # ------------------------------------------------------------------ #
    def doc_type_names(self) -> dict[str, str]:
        """``{文档编号: 中文名}``（页面与合并器共用）。"""
        return self._doc_type_names()

    def assemble_bid(self, project_id: str, include_inner: bool = False) -> dict[str, Any]:
        """把**已落库的章节**按分册合并成"一本标书"（不调用 LLM）。

        分册口径来自配置 ``bid_volumes``（改配置即可调整，无需改代码）；
        "内部材料"（模拟评标报告 / 投标策略建议书）默认不并入。
        """
        from src.output.bid_assembler import BidAssembler

        assembler = BidAssembler(self.config)
        result = assembler.assemble(
            project_id=project_id,
            project_name=self._project_name(project_id),
            sections_provider=lambda doc_type: self.load_document_sections(project_id, doc_type),
            doc_names=self._doc_type_names(),
            include_inner=include_inner,
        )
        payload = result.to_dict()
        detail = ("分册 " + "、".join(f"{v.name}（{len(v.docs)} 个文档）" for v in result.volumes)
                  + (f"；空册：{'、'.join(result.empty_volumes)}" if result.empty_volumes else "")
                  + (f"；未并入内部材料：{'、'.join(result.skipped_inner)}"
                     if result.skipped_inner else ""))
        self.db.log_operation("assemble", project_id=project_id, detail=detail[:900])
        return payload

    def package_outputs(self, project_id: str) -> str:
        """把该项目产物目录打包为 zip（交付/留档用）。"""
        from src.output.bid_assembler import BidAssembler

        path = BidAssembler(self.config).package(project_id)
        self.db.log_operation("package", project_id=project_id,
                              detail=f"{Path(path).name}（{Path(path).stat().st_size // 1024}KB）")
        return path

    def load_sections(self, project_id: str) -> list[BidSection]:
        """读取已生成的技术方案章节（内存缓存 → 落库章节 → 回退数据库重建）。

        Web 页面切换、任务转后台或服务重启后仍能取到章节内容，
        供在线预览与合规规则检查共用（避免依赖运行期私有缓存）。
        """
        cached = self._sections.get(project_id)
        if cached:
            return list(cached)
        persisted = self.load_document_sections(project_id, TECH_DOC_TYPE)
        if persisted:
            return persisted
        return list(self._extract_sections(project_id))

    def _check_review_gate(self, project_id: str) -> None:
        """硬门禁：存在待复核需求时阻断生成。"""
        if not self.config.requirement_classification.review_gate.enabled:
            self.db.log_operation("generate", project_id=project_id,
                                  detail="gate_disabled", status="success")
            logger.warning("review_gate 已关闭：跳过待复核检查（project_id={}）", project_id)
            return
        pending = self.db.count_pending_reviews(project_id)
        if pending:
            self.db.log_operation("generate", project_id=project_id,
                                  detail=f"blocked_by_review_gate: {pending}",
                                  status="failed")
            raise ReviewGateError(pending)

    # ------------------------------------------------------------------ #
    # 阶段级门禁（FR-024，C11：防"跳过前置阶段"的误操作；消息即行动指引）
    # ------------------------------------------------------------------ #
    def _ensure_analysis_done(self, project_id: str) -> None:
        """生成前必须有需求点（即解析与分析已完成）。"""
        row = self.db.query_one(
            "SELECT COUNT(*) AS c FROM requirements WHERE project_id = ?", (project_id,))
        if not row or not row["c"]:
            raise StageError(
                "尚未提取需求点：请先在「① 招标解析」完成解析与需求分析，再生成方案。")

    def _ensure_sections_exist(self, project_id: str) -> None:
        """检查前必须有已生成的正文。"""
        if not self.load_sections(project_id):
            raise StageError(
                "尚无已生成的方案正文：请先在「② 方案生成」生成文档，再做合规检查。")

    def scoring_status(self, project_id: str) -> dict:
        """评分分析三态（FR-020）：no_hit / no_items / ok 及关键词命中统计。"""
        report = self._scoring_status.get(project_id)
        if report is None:
            return {"status": "unknown", "status_label": "尚未分析评分标准",
                    "scanned_blocks": 0, "hint_hits": {}, "candidate_blocks": 0,
                    "items_count": 0}
        return report.to_dict()

    def latest_document_path(self, project_id: str, doc_type: str = TECH_DOC_TYPE) -> str | None:
        """最近一次成功生成的文档输出路径（暗标自查等用）。"""
        row = self.db.query_one(
            "SELECT output_file FROM generation_tasks WHERE project_id = ? AND doc_type = ? "
            "AND output_file IS NOT NULL ORDER BY version DESC LIMIT 1",
            (project_id, doc_type))
        return row["output_file"] if row else None

    def _next_version(self, project_id: str, doc_type: str) -> int:
        return self.db.latest_task_version(project_id, doc_type) + 1

    def _persist_tasks(self, project_id: str, result: BatchResult) -> None:
        for doc_type, doc in result.documents.items():
            task_id = self.db.create_generation_task(project_id, doc_type, version=1)
            self.db.finish_generation_task(
                task_id,
                output_file=doc.output_path,
                word_count=doc.word_count,
                sections_count=doc.sections_count,
                error_message=doc.error_message,
            )

    def _extract_sections(self, project_id: str) -> list[BidSection]:
        """从数据库重建已生成的技术方案章节。"""
        sections: list[BidSection] = []
        for idx, row in enumerate(self.db.query_requirements(project_id), start=1):
            if row["generated_content"]:
                sections.append(BidSection(
                    section_id=f"S{idx:03d}", title="", level=1,
                    content=row["generated_content"],
                    responding_req_ids=[row["id"]],
                ))
        return sections

    # ------------------------------------------------------------------ #
    # Phase 3：检查
    # ------------------------------------------------------------------ #
    def step_check(self, project_id: str, use_llm: bool = True) -> ComplianceReport:
        """响应完整性检查 + 合规检查，结果落库。"""
        started = time.time()
        self._ensure_sections_exist(project_id)      # FR-024 阶段门禁：无正文不得检查
        # 占位项不参与合规性判定（它不是真实需求，其缺口由复核门禁负责）
        requirements = self.load_requirements(project_id, include_placeholders=False)
        sections = self.load_sections(project_id)

        report = self.checker.check(requirements, sections, use_llm=use_llm)
        compliance = self.compliance.check_all(sections)

        if report.critical_gaps:
            report.overall_assessment += (
                f" 另有 {len(compliance.findings)} 项合规问题待处理。"
            )
        self.db.insert_compliance_check(project_id, report)
        self.db.log_operation("check", project_id=project_id,
                              detail=json.dumps(report.to_dict() if hasattr(report, "to_dict")
                                                else {"rate": report.response_rate},
                                                ensure_ascii=False)[:1000],
                              duration_sec=round(time.time() - started, 2))
        self.db.update_project_status(project_id, PROJECT_COMPLETED)   # 实证 #23：状态闭环
        return report

    # ------------------------------------------------------------------ #
    # 一键执行
    # ------------------------------------------------------------------ #
    def run_full(self, file_path: str | Path, doc_types: list[str] | None = None,
                 parsed_raw: dict | None = None,
                 generate: bool = True) -> dict[str, Any]:
        """解析 → 分析 → （可选）生成 → 检查。"""
        project_id = self.step_parse(file_path, parsed_raw=parsed_raw)
        analysis = self.step_analyze(project_id)

        generated: dict[str, Any] = {}
        if generate and analysis.requirements:
            try:
                generated = self.step_generate(project_id, doc_types)
            except ReviewGateError as exc:
                logger.warning("{}", exc)
                generated = {"blocked": str(exc),
                             "pending_reviews": exc.pending_count}
        else:
            logger.info("跳过生成阶段（未提取到需求或显式关闭）")

        report = self.step_check(project_id, use_llm=bool(generated.get("results")))
        self.db.update_project_status(project_id, PROJECT_COMPLETED)

        return {
            "project_id": project_id,
            "requirements_summary": analysis.summary(),
            "pending_reviews": analysis.review_count,
            "generated_documents": generated,
            "compliance_report": {
                "total": report.total_requirements,
                "fully_responded": report.fully_responded,
                "response_rate": report.response_rate,
                "critical_gaps": report.critical_gaps,
                "assessment": report.overall_assessment,
            },
        }

    # ------------------------------------------------------------------ #
    # 辅助访问
    # ------------------------------------------------------------------ #
    def load_requirements(self, project_id: str,
                          include_placeholders: bool = True) -> list[RequirementPoint]:
        """从数据库读取需求点。

        Args:
            include_placeholders: 是否包含"提取失败占位项"。占位项不是真实需求，
                仅用于强制人工补录，故 **生成与合规检查必须传 False**
                （需求审核页则用默认值 True，以便专家看到缺口）。
        """
        requirements = [RequirementPoint.from_mapping(row)
                        for row in self.db.query_requirements(project_id)]
        if include_placeholders:
            return requirements
        return [req for req in requirements if not req.is_placeholder]

    def pending_reviews(self, project_id: str) -> list[RequirementPoint]:
        """待人工复核的需求点。"""
        return [RequirementPoint.from_mapping(row)
                for row in self.db.query_requirements(project_id, needs_review=True)]

    def review_requirement(self, req_id: str, mandatory_level: str) -> None:
        """人工复核：回写等级并解除复核标记。"""
        self.db.update_requirement_level(req_id, mandatory_level, needs_review=False)
        self.db.log_operation("review", detail=f"{req_id} -> {mandatory_level}")

    def _project_name(self, project_id: str) -> str:
        row = self.db.get_project(project_id)
        return (row["name"] if row else "") or "未命名项目"

    def _buyer_name(self, project_id: str) -> str:
        row = self.db.get_project(project_id)
        return (row["buyer_name"] if row else "") or ""
