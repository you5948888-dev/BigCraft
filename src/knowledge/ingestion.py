"""知识库数据导入器（模块 M05）。

依据 docs/04 §5.3 与 D16，支持 JSON / TXT / MD / PDF / Word 多种格式导入：
- :meth:`ingest_company_data` 读取 ``knowledge_base/company/*.json``
- :meth:`ingest_rules`        读取 ``knowledge_base/rule/*.json``
- :meth:`ingest_historical_bid` 用 MinerU 解析历史标书 → 分块 → 入库
- :meth:`ingest_directory`    批量导入目录下所有文件
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from loguru import logger

from src.config import PROJECT_ROOT, AppConfig
from src.knowledge.knowledge_manager import KB_IDS, KnowledgeManager

#: 扩展名 → 导入方式
TEXT_SUFFIXES = (".txt", ".md", ".markdown")
JSON_SUFFIXES = (".json",)
DOC_SUFFIXES = (".pdf", ".doc", ".docx")

#: 文本文件切分的目标段长（字符）
TEXT_CHUNK_SIZE = 800

#: 默认知识库根目录
DEFAULT_KB_ROOT = PROJECT_ROOT / "knowledge_base"

#: 目录名 → 知识库 ID
DIR_TO_KB = {
    "company": "company",
    "project": "project",
    "industry": "industry",
    "template": "template",
    "material": "material",
    "rule": "rule",
}


class KnowledgeIngestor:
    """知识库数据导入器。"""

    def __init__(self, config: AppConfig, knowledge_manager: KnowledgeManager | None = None,
                 db_manager: Any | None = None) -> None:
        self.config = config
        self.km = knowledge_manager or KnowledgeManager(config)
        self.db = db_manager
        #: 最近一次文档解析的内容块数（供预览/索引记录）
        self._last_blocks: int | None = None

    # ------------------------------------------------------------------ #
    # 通用入口
    # ------------------------------------------------------------------ #
    def ingest_file(self, kb_id: str, file_path: str | Path, doc_type: str = "") -> int:
        """按扩展名自动分发导入。"""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {path}")

        documents = self.build_documents(kb_id, path, doc_type)
        if documents is None:
            logger.warning("不支持的文件格式，已跳过: {}", path.name)
            return 0
        blocks = getattr(self, "_last_blocks", None)
        return self._store(kb_id, documents, path, doc_type, monitor_blocks=blocks)

    # ------------------------------------------------------------------ #
    # 分块构建（供预览：只算不写）
    # ------------------------------------------------------------------ #
    def build_documents(self, kb_id: str, file_path: str | Path,
                        doc_type: str = "") -> list[dict] | None:
        """按扩展名构建待入库条目（**不写入任何存储**，供前端分块预览）。

        Returns:
            条目列表；不支持的格式返回 ``None``。
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {path}")

        suffix = path.suffix.lower()
        if suffix in JSON_SUFFIXES:
            return self._build_from_json(kb_id, path, doc_type)
        if suffix in TEXT_SUFFIXES:
            return self._build_from_text(kb_id, path, doc_type)
        if suffix in DOC_SUFFIXES:
            return self._build_from_document(kb_id, path, doc_type)
        return None

    def preview_file(self, kb_id: str, file_path: str | Path, doc_type: str = "") -> dict:
        """分块预览：返回分块明细与统计，**不写入向量库与索引表**。"""
        path = Path(file_path)
        documents = self.build_documents(kb_id, path, doc_type)
        if documents is None:
            raise ValueError(f"不支持的文件格式: {path.suffix}（支持 "
                             f"{JSON_SUFFIXES + TEXT_SUFFIXES + DOC_SUFFIXES}）")

        chunks = [
            {
                "序号": i + 1,
                "ID": doc["id"],
                "字符数": len(doc["text"]),
                "内容预览": doc["text"][:200],
                "来源": doc["metadata"].get("source_file", ""),
                "章节路径": doc["metadata"].get("heading_path", ""),
                "页码": doc["metadata"].get("page_number", ""),
            }
            for i, doc in enumerate(documents)
        ]
        total_chars = sum(len(d["text"]) for d in documents)
        return {
            "source_file": path.name,
            "file_format": path.suffix.lstrip(".").lower(),
            "kb_id": kb_id,
            "chunk_count": len(documents),
            "total_chars": total_chars,
            "avg_chars": round(total_chars / len(documents)) if documents else 0,
            "blocks": getattr(self, "_last_blocks", None),
            "chunks": chunks,
        }

    # ------------------------------------------------------------------ #
    # 分格式构建
    # ------------------------------------------------------------------ #
    def _build_from_json(self, kb_id: str, path: Path, doc_type: str) -> list[dict]:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)

        records = data if isinstance(data, list) else [data]
        #: 文件级示例标记（有的文件把 `_example` 写在顶层，有的写在每条记录上）
        file_is_example = bool(data.get("_example")) if isinstance(data, dict) else False
        documents: list[dict] = []
        for idx, record in enumerate(records):
            if not isinstance(record, dict):
                continue
            text = self._record_to_text(record)
            if not text:
                continue
            metadata = {k: v for k, v in record.items()
                        if not isinstance(v, (dict, list)) and not k.startswith("_")}
            metadata.update({"source_file": path.name, "doc_type": doc_type or kb_id})
            # C24/FR-031 的可执行部分：把"示例数据"这件事**带进向量库**，
            # 检索侧据此排除或标注——否则示例资质会被当成真实内容写进标书（实证 #19）。
            metadata["is_example"] = bool(record.get("_example")) or file_is_example
            documents.append({"id": f"{kb_id}-{path.stem}-{idx:04d}",
                              "text": text, "metadata": metadata})
        return documents

    def _build_from_text(self, kb_id: str, path: Path, doc_type: str) -> list[dict]:
        content = path.read_text(encoding="utf-8", errors="ignore")
        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]

        documents: list[dict] = []
        buffer = ""
        for para in paragraphs:
            buffer = f"{buffer}\n\n{para}".strip() if buffer else para
            if len(buffer) >= TEXT_CHUNK_SIZE:
                documents.append(self._text_document(kb_id, path, doc_type, len(documents), buffer))
                buffer = ""
        if buffer:
            documents.append(self._text_document(kb_id, path, doc_type, len(documents), buffer))
        return documents

    def _build_from_document(self, kb_id: str, path: Path, doc_type: str) -> list[dict]:
        """PDF / Word：MinerU 解析 → 标准化 → 语义分块（不写入）。"""
        from src.analyzer.chunker import SemanticChunker
        from src.parser.document_standardizer import DocumentStandardizer
        from src.parser.mineru_parser import MinerUAPIParser

        import os

        parser = MinerUAPIParser(
            self.config.parser,
            api_key=os.getenv("MINERU_API_KEY", ""),
            base_url=os.getenv("MINERU_API_BASE_URL", ""),
        )
        parsed_raw = parser.parse(path)
        document = DocumentStandardizer().standardize(parsed_raw, path.name)
        chunks = SemanticChunker(self.config.chunking).chunk(document)
        self._last_blocks = document.total_blocks

        documents: list[dict] = []
        for chunk in chunks:
            if not chunk.text.strip():
                continue
            documents.append({
                "id": f"{kb_id}-{path.stem}-{chunk.chunk_id}",
                "text": chunk.text,
                "metadata": {
                    "source_file": path.name,
                    "doc_type": doc_type or kb_id,
                    "heading_path": chunk.heading_path_str,
                    "page_number": chunk.page_range[0],
                },
            })
        return documents

    # ------------------------------------------------------------------ #
    # JSON
    # ------------------------------------------------------------------ #
    def ingest_json_to_kb(self, kb_id: str, json_path: str | Path, doc_type: str = "") -> int:
        """导入 JSON 文件：每条记录转为一个知识条目。"""
        path = Path(json_path)
        return self._store(kb_id, self._build_from_json(kb_id, path, doc_type), path, doc_type)

    @staticmethod
    def _record_to_text(record: dict) -> str:
        """把结构化记录拼为可检索文本。"""
        parts: list[str] = []
        for key, value in record.items():
            if key.startswith("_") or value in ("", None, [], {}):
                continue
            if isinstance(value, (list, tuple)):
                value = "、".join(str(v) for v in value)
            elif isinstance(value, dict):
                value = "；".join(f"{k}:{v}" for k, v in value.items())
            parts.append(f"{key}：{value}")
        return "\n".join(parts)

    # ------------------------------------------------------------------ #
    # 文本
    # ------------------------------------------------------------------ #
    def ingest_text_file(self, kb_id: str, file_path: str | Path, doc_type: str = "") -> int:
        """导入 TXT / Markdown：按段落聚合为固定长度的条目。"""
        path = Path(file_path)
        return self._store(kb_id, self._build_from_text(kb_id, path, doc_type), path, doc_type)

    @staticmethod
    def _text_document(kb_id: str, path: Path, doc_type: str, idx: int, text: str) -> dict:
        return {
            "id": f"{kb_id}-{path.stem}-{idx:04d}",
            "text": text,
            "metadata": {"source_file": path.name, "doc_type": doc_type or kb_id,
                         "chunk_index": idx},
        }

    # ------------------------------------------------------------------ #
    # PDF / Word（经 MinerU 解析）
    # ------------------------------------------------------------------ #
    def ingest_document_file(self, kb_id: str, file_path: str | Path, doc_type: str = "") -> int:
        """PDF / Word：MinerU 解析 → 标准化 → 语义分块 → 入库。"""
        path = Path(file_path)
        documents = self._build_from_document(kb_id, path, doc_type)
        return self._store(kb_id, documents, path, doc_type,
                           monitor_blocks=self._last_blocks)

    # ------------------------------------------------------------------ #
    # 目录批量导入
    # ------------------------------------------------------------------ #
    def ingest_directory(self, kb_id: str, dir_path: str | Path, doc_type: str = "") -> int:
        """批量导入目录下的所有受支持文件。"""
        directory = Path(dir_path)
        if not directory.exists():
            logger.warning("目录不存在: {}", directory)
            return 0

        total = 0
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or path.name.startswith("."):
                continue
            try:
                total += self.ingest_file(kb_id, path, doc_type)
            except Exception as exc:  # noqa: BLE001 - 单文件失败不中断
                logger.warning("导入失败 {}: {}", path.name, exc)
        logger.info("目录导入完成: {} -> {} 条", directory, total)
        return total

    # ------------------------------------------------------------------ #
    # 预置数据
    # ------------------------------------------------------------------ #
    def ingest_company_data(self, root: str | Path | None = None) -> int:
        """自动读取 ``knowledge_base/company/*.json``。"""
        base = Path(root) if root else DEFAULT_KB_ROOT / "company"
        total = 0
        for path in sorted(base.glob("*.json")):
            total += self.ingest_json_to_kb("company", path, doc_type=path.stem)
        logger.info("企业知识库导入完成: {} 条", total)
        return total

    def ingest_rules(self, root: str | Path | None = None) -> int:
        """自动读取 ``knowledge_base/rule/*.json``。"""
        base = Path(root) if root else DEFAULT_KB_ROOT / "rule"
        total = 0
        for path in sorted(base.glob("*.json")):
            total += self.ingest_json_to_kb("rule", path, doc_type=path.stem)
        logger.info("规则库导入完成: {} 条", total)
        return total

    def ingest_historical_bid(self, file_path: str | Path, kb_id: str = "project") -> int:
        """用 MinerU 解析历史标书（PDF/Word）→ 分块 → 入库。"""
        return self.ingest_document_file(kb_id, file_path, doc_type="historical_bid")

    def ingest_all_defaults(self) -> dict[str, int]:
        """首次运行时导入全部预置数据（幂等）。"""
        result: dict[str, int] = {}
        for sub in sorted(DEFAULT_KB_ROOT.iterdir()) if DEFAULT_KB_ROOT.exists() else []:
            if not sub.is_dir():
                continue
            kb_id = DIR_TO_KB.get(sub.name)
            if kb_id is None or kb_id not in KB_IDS:
                continue
            count = 0
            for path in sorted(sub.rglob("*")):
                if path.is_file() and not path.name.startswith("."):
                    try:
                        count += self.ingest_file(kb_id, path, doc_type=path.stem)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("预置导入失败 {}: {}", path.name, exc)
            result[kb_id] = count
        logger.info("预置知识库导入完成: {}", result)
        return result

    # ------------------------------------------------------------------ #
    # 内部
    # ------------------------------------------------------------------ #
    def _store(self, kb_id: str, documents: list[dict], path: Path,
               doc_type: str, monitor_blocks: int | None = None) -> int:
        """写入 Chroma 向量库 + SQLite 索引表。"""
        count = self.km.ingest(kb_id, documents)

        if self.db is not None and count:
            try:
                self.db.insert_kb_document(
                    kb_id=kb_id,
                    source_file=path.name,
                    file_format=path.suffix.lstrip(".").lower(),
                    doc_type=doc_type or kb_id,
                    chunk_count=count,
                    metadata={"blocks": monitor_blocks} if monitor_blocks else {},
                )
            except Exception as exc:  # noqa: BLE001 - 索引写入失败不影响向量入库
                logger.warning("kb_documents 索引写入失败: {}", exc)
        return count
