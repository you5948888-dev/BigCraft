"""RAG 检索器（模块 M05）。

依据 docs/04 §5.2：调用 :class:`KnowledgeManager` 检索 → 过滤相似度阈值 →
拼接为可直接注入 Prompt 的参考文本。
"""

from __future__ import annotations

import hashlib

from loguru import logger

from src.config import AppConfig
from src.knowledge.knowledge_manager import DEFAULT_TOP_K, KnowledgeManager, RetrievedChunk

#: 拼接参考文本时的单条截断长度
MAX_ITEM_CHARS = 800

#: 示例数据在注入 Prompt 时的**约束标注**：不删（保演示/可追溯），但明确禁止当真实资质用
EXAMPLE_INJECT_NOTE = "（示例数据·仅用于演示，**不得作为我方资质/业绩/案例写入**）"


def _is_example(chunk: RetrievedChunk) -> bool:
    """该检索结果是否来自示例数据（C24/FR-031：摄取时打标，此处读取）。"""
    return bool(chunk.metadata.get("is_example"))


def _citation_ref(chunk: RetrievedChunk) -> str:
    """生成稳定引用标识：``kb://<kb_id>/<来源>#<内容摘要前 8 位>``。"""
    digest = hashlib.md5(chunk.content.encode("utf-8")).hexdigest()[:8]
    source = str(chunk.metadata.get("source_file") or chunk.metadata.get("title") or "-")
    return f"kb://{chunk.kb_id}/{source}#{digest}"


class RAGRetriever:
    """RAG 检索器。"""

    def __init__(self, config: AppConfig, knowledge_manager: KnowledgeManager | None = None) -> None:
        self.config = config
        self.km = knowledge_manager or KnowledgeManager(config)
        self.threshold = config.knowledge.similarity_threshold
        #: 示例数据是否参与生成（默认**排除**：知识库无真实资料时，宁可引用为空，
        #: 也不能把示例资质当成真实内容写进标书——D35/D38）
        self.exclude_example = bool(getattr(config.knowledge, "exclude_example_data", True))
        #: 最近一次检索**被排除的示例条目数**（供页面/日志如实报告）
        self.last_excluded_example = 0
        #: 中标项目回流内容的加权（FR-017）：命中 `from_won_bid` 的条目相似度 +boost，
        #: 使"曾经中标的方案"优先被参考——这是**最小闭环**（计数式加权，不做模型训练）
        self.won_bid_boost = float(getattr(config.knowledge, "won_bid_boost", 0.05) or 0.0)

    # ------------------------------------------------------------------ #
    def retrieve_chunks(self, query: str, kb_ids: list[str] | None = None,
                        context: str = "", top_k: int | None = None,
                        include_example: bool | None = None) -> list[RetrievedChunk]:
        """检索并过滤低相似度结果（默认同时**排除示例数据**）。"""
        depth = top_k or self.config.knowledge.top_k or DEFAULT_TOP_K

        if kb_ids:
            chunks = self.km.search_across(kb_ids, query, top_k=depth * 2)
        else:
            chunks = self.km.smart_search(query, context=context, top_k=depth * 2)

        # 示例数据过滤（C24）：放在阈值过滤**之前**——否则"阈值不够→回退保留前 N 条"
        # 的兜底逻辑会把刚排除的示例数据又捡回来。
        use_example = (not self.exclude_example) if include_example is None else include_example
        self.last_excluded_example = 0
        if not use_example:
            examples = [c for c in chunks if _is_example(c)]
            if examples:
                self.last_excluded_example = len(examples)
                logger.info("检索命中 {} 条示例数据，已按配置排除（知识库无真实资料）",
                            len(examples))
            chunks = [c for c in chunks if not _is_example(c)]

        # FR-017：中标回流内容加权（只影响**排序**，不改变相似度数值本身）
        if self.won_bid_boost and chunks:
            chunks = sorted(chunks, key=self._rank_score, reverse=True)

        kept = [
            c for c in chunks
            if c.score is None or c.score >= self.threshold
        ]
        if not kept and chunks:
            logger.debug("检索结果全部低于相似度阈值 {}，保留原始前 {} 条", self.threshold, depth)
            kept = chunks[:depth]

        result = kept[:depth]
        logger.debug("RAG 检索: query={!r} -> {} 条", query[:40], len(result))
        return result

    def _rank_score(self, chunk: RetrievedChunk) -> float:
        """排序分：相似度 + 中标回流加权（FR-017）。"""
        score = chunk.score if chunk.score is not None else 0.0
        if chunk.metadata.get("from_won_bid"):
            return score + self.won_bid_boost
        return score

    def retrieve(self, query: str, kb_ids: list[str] | None = None,
                 context: str = "", top_k: int | None = None) -> str:
        """返回拼接后的参考文本（供 Prompt 变量注入）。"""
        text, _ = self.retrieve_with_citations(query, kb_ids=kb_ids, context=context,
                                               top_k=top_k)
        return text

    def retrieve_with_citations(self, query: str, kb_ids: list[str] | None = None,
                                context: str = "", top_k: int | None = None,
                                ) -> tuple[str, list[dict]]:
        """检索并返回 ``(拼接文本, 引用清单)``（FR-026 引用溯源）。

        引用条目：``{kb_id, source, score, snippet, ref}``——
        ``ref`` 为稳定引用标识（kb_id + 来源 + 内容摘要哈希），
        供前端展示"这条内容来自知识库的哪份文件"，避免"生成内容无出处"。
        """
        chunks = self.retrieve_chunks(query, kb_ids=kb_ids, context=context, top_k=top_k)
        if not chunks:
            return "（无可用参考内容）", []

        blocks: list[str] = []
        citations: list[dict] = []
        for chunk in chunks:
            source = str(chunk.metadata.get("source_file")
                         or chunk.metadata.get("title") or "")
            example = _is_example(chunk)
            header = f"[{chunk.kb_id}]{' ' + source if source else ''}"
            if example:                      # 仅在显式允许示例数据时才可能走到这里
                header += f" {EXAMPLE_INJECT_NOTE}"
            body = chunk.content[:MAX_ITEM_CHARS]
            blocks.append(f"{header}\n{body}")
            citations.append({
                "kb_id": chunk.kb_id,
                "source": source or "（未记录来源）",
                "score": chunk.score,
                "snippet": chunk.content[:120],
                "ref": _citation_ref(chunk),
                # C24：引用是否来自示例数据 → 页面显示"⚠ 示例数据"，避免被当真实依据
                "example": example,
            })
        return "\n\n---\n\n".join(blocks), citations
