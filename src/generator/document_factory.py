"""文档工厂（模块 M03，工厂模式，依据 D14）。

- 新增文档类型：写一个 Generator 子类 + 在 ``document_types.yaml`` 注册即可，
  **无需修改本工厂**；
- 批量生成：:meth:`generate_all` 一键生成全部所需文档；
- 失败隔离：单个文档生成失败不影响其他文档（异常被捕获并记录）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from loguru import logger

from src.config import AppConfig, DocumentTypeSpec
from src.generator.generators import (
    GENERATOR_CLASSES,
    GenerationContext,
    get_generator_registry,
)
from src.generator.generators.base import BaseGenerator, GenerationCancelled
from src.models.proposal import GeneratedDocument


class UnsupportedDocType(Exception):
    """请求的文档类型未注册。"""


@dataclass
class BatchResult:
    """批量生成结果。"""

    documents: dict[str, GeneratedDocument] = field(default_factory=dict)
    #: 本次批量是否因**用户取消**而提前结束（FR-054）
    cancelled: bool = False

    @property
    def succeeded(self) -> list[str]:
        return [k for k, v in self.documents.items() if v.ok]

    @property
    def failed(self) -> list[str]:
        return [k for k, v in self.documents.items() if not v.ok]

    def to_dict(self) -> dict:
        return {
            "total": len(self.documents),
            "succeeded": self.succeeded,
            "failed": self.failed,
            "cancelled": self.cancelled,
            "results": {
                k: {"output": v.output_path, "error": v.error_message}
                for k, v in self.documents.items()
            },
        }


class DocumentFactory:
    """依据 ``document_types.yaml`` 创建并执行 Generator。"""

    def __init__(self, config: AppConfig, **deps: Any) -> None:
        self.config = config
        self.deps = deps
        self._classes = get_generator_registry()
        self._by_key = {cls.key: cls for cls in GENERATOR_CLASSES}

    # ------------------------------------------------------------------ #
    def resolve_spec(self, doc_type: str) -> DocumentTypeSpec:
        """按 DOC 编号或注册键解析文档类型。"""
        try:
            return self.config.doc_type_spec(doc_type)
        except Exception as exc:  # noqa: BLE001
            raise UnsupportedDocType(f"未注册的文档类型: {doc_type}") from exc

    def create(self, doc_type: str) -> BaseGenerator:
        """创建 Generator 实例。"""
        spec = self.resolve_spec(doc_type)
        cls = self._classes.get(spec.generator) or self._by_key.get(spec.key)
        if cls is None:
            raise UnsupportedDocType(
                f"文档类型 {doc_type} 声明的 Generator「{spec.generator}」未实现"
            )
        return cls(
            config=self.config,
            llm_router=self.deps.get("llm_router"),
            prompt_builder=self.deps.get("prompt_builder"),
            knowledge_manager=self.deps.get("knowledge_manager"),
            rag_retriever=self.deps.get("rag_retriever"),
            db_manager=self.deps.get("db_manager"),
            docx_exporter=self.deps.get("docx_exporter"),
            xlsx_exporter=self.deps.get("xlsx_exporter"),
            extra_params=spec.generator_params,
        )

    # ------------------------------------------------------------------ #
    def generate(self, doc_type: str, context: GenerationContext) -> GeneratedDocument:
        """生成单个文档。"""
        generator = self.create(doc_type)
        generator._citations = []                     # FR-026：每个文档独立采集
        generator._rag_degraded = False               # FR-044：每个文档独立判定
        generator._example_excluded = 0               # C24：示例数据排除计数独立
        doc = generator.generate(context)
        doc.kb_citations = list(generator._citations)
        doc.rag_degraded = generator._rag_degraded
        doc.example_excluded = int(generator._example_excluded or 0)
        # 文档级引用挂到每个章节（生成该文档的 Prompt 注入了这些检索结果）
        if doc.sections and doc.kb_citations:
            for section in doc.sections:
                if not section.kb_citations:
                    section.kb_citations = list(doc.kb_citations)
        return doc

    def generate_all(self, doc_types: list[str], context: GenerationContext,
                     workers: int | None = None,
                     doc_timeout_sec: int | None = None,
                     on_progress: Callable[[str, int, int], None] | None = None,
                     cancel_check: Callable[[], bool] | None = None) -> BatchResult:
        """批量生成（失败隔离；``workers>1`` 时线程池并行）。

        文档之间相互独立（不同输出文件、独立失败隔离），且耗时集中在 LLM 调用
        （I/O 密集），故用线程池并行安全且有效。``workers<=1`` 退化为串行。

        ``doc_timeout_sec``：单文档看门狗（并行模式生效）。超时即标记该文档失败并
        继续处理其余文档——避免底层调用异常挂起时整批永久等待（2026-09-13 事故加固）。

        ``on_progress(doc_type, done, total)``：**文档粒度**进度回调（FR-034）。
        回调在生成完成的瞬间触发（并行下由主线程调用，故天然串行、无并发写冲突）；
        回调自身异常被吞掉，绝不影响生成。
        """
        workers = max(1, int(workers if workers is not None else 1))
        timeout = int(doc_timeout_sec or 0)
        total = len(doc_types)
        result = BatchResult()
        done = 0
        # FR-054：把取消检查点交给上下文（生成器在章节间/文档间自行检查）
        context.extra["cancel_check"] = cancel_check
        result.cancelled = False

        def _report(doc_type: str) -> None:
            nonlocal done
            done += 1
            if on_progress is None:
                return
            try:
                on_progress(doc_type, done, total)
            except Exception:  # noqa: BLE001 - 进度上报失败不影响生成
                logger.debug("进度回调异常（已忽略）: doc_type={}", doc_type)

        def _one(doc_type: str) -> GeneratedDocument:
            try:
                return self.generate(doc_type, context)
            except GenerationCancelled:
                # 取消是"止损"而非失败：如实标记，已完成的成果保持不动
                logger.warning("文档 {} 因用户取消而中止", doc_type)
                result.cancelled = True
                return GeneratedDocument(
                    doc_type=doc_type, name=doc_type,
                    error_message="已被用户取消（该文档未完成，可稍后重新生成）",
                )
            except Exception as exc:  # noqa: BLE001 - 失败隔离
                logger.error("文档 {} 生成失败: {}", doc_type, exc)
                return GeneratedDocument(
                    doc_type=doc_type, name=doc_type, error_message=str(exc)
                )

        if workers > 1 and len(doc_types) > 1:
            from concurrent.futures import ThreadPoolExecutor

            pool = ThreadPoolExecutor(max_workers=min(workers, len(doc_types)))
            try:
                futures = {pool.submit(_one, dt): dt for dt in doc_types}
                for future, doc_type in futures.items():
                    try:
                        result.documents[doc_type] = future.result(
                            timeout=timeout if timeout > 0 else None)
                    except TimeoutError:
                        logger.error("文档 {} 生成超时（>{}s），已跳过", doc_type, timeout)
                        result.documents[doc_type] = GeneratedDocument(
                            doc_type=doc_type, name=doc_type,
                            error_message=f"生成超时（>{timeout}s），已跳过，请重试该文档",
                        )
                    _report(doc_type)
            finally:
                # 关键：非阻塞关闭。超时的任务线程可能仍在运行，不能在此等待它结束，
                # 否则看门狗形同虚设（整批仍被拖住）。
                pool.shutdown(wait=False, cancel_futures=True)
            logger.info("批量生成完成（并行×{}, 超时{}s）: 成功 {} / 失败 {}",
                        workers, timeout or "无", len(result.succeeded), len(result.failed))
        else:
            for doc_type in doc_types:
                result.documents[doc_type] = _one(doc_type)
                _report(doc_type)
            logger.info(
                "批量生成完成: 成功 {} / 失败 {}",
                len(result.succeeded), len(result.failed),
            )
        return result

    # ------------------------------------------------------------------ #
    def available_types(self, bid_only: bool = True) -> list[str]:
        """列出可生成的文档编号。"""
        specs = self.config.bid_document_types() if bid_only else self.config.document_types
        return sorted(specs.keys())
