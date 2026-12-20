"""语义分块器（模块 M02）。

依据 docs/04 §2.1 与 D09，遵循 5 条分块原则：
1. 需求完整性——一个需求描述不被切断；
2. 表格跟随——表格与其前置描述在同一 chunk；
3. 上下文窗口——每 chunk ≤ max_tokens（默认 2500）；
4. 章节路径携带——每 chunk 带完整 heading_path；
5. 跨 chunk 重叠——相邻 chunk 约 12% 重叠。
"""

from __future__ import annotations

import math
import re

from loguru import logger

from src.config import ChunkingConfig
from src.models.document import (
    BLOCK_TABLE,
    BLOCK_TITLE,
    Chunk,
    DocumentBlock,
    ParsedDocument,
)

# TODO(待确认:Q-13)：tiktoken 与 DeepSeek tokenizer 的估算偏差待对齐
try:  # pragma: no cover - 依赖可选
    import tiktoken

    _ENCODER = tiktoken.get_encoding("cl100k_base")
except Exception:  # noqa: BLE001 - 无 tiktoken 时退化为估算
    _ENCODER = None

#: 文本块的切分单元：句末标点或换行（保留分隔符）
_SENTENCE_UNIT_RE = re.compile(r"[^。；！？!?;\n]*(?:[。；！？!?;\n]+|$)")
#: 表格块的切分单元：完整的一行 `</tr>`（保留行尾）
_TABLE_ROW_RE = re.compile(r".*?</tr>", re.DOTALL)


def count_tokens(text: str) -> int:
    """统计文本 token 数；无 tiktoken 时按中英文字符估算。"""
    if not text:
        return 0
    if _ENCODER is not None:
        return len(_ENCODER.encode(text))
    # 退化估算：CJK 字符约 1 token，ASCII 约 4 字符 1 token
    cjk = sum(1 for ch in text if ord(ch) > 0x2E80)
    ascii_len = len(text) - cjk
    return cjk + math.ceil(ascii_len / 4)


class SemanticChunker:
    """语义分块器。"""

    def __init__(self, chunking_config: ChunkingConfig) -> None:
        self.config = chunking_config
        self.max_tokens = chunking_config.max_tokens
        self.overlap_ratio = chunking_config.overlap_ratio
        self.keep_table_with_context = chunking_config.keep_table_with_context

    # ------------------------------------------------------------------ #
    def chunk(self, document: ParsedDocument) -> list[Chunk]:
        """将 ParsedDocument 切分为 Chunk 列表。"""
        chunks: list[Chunk] = []
        current: list[DocumentBlock] = []
        current_tokens = 0
        current_heading: list[str] = []
        index = 0

        def flush() -> None:
            nonlocal current, current_tokens, index
            if not current:
                return
            chunks.append(self._make_chunk(index, current, current_heading))
            index += 1
            overlap_blocks = self._tail_overlap(current)
            current = list(overlap_blocks)
            current_tokens = sum(count_tokens(b.markdown or b.content) for b in current)

        for block in document.blocks:
            # 原则4：标题只更新章节路径，不进入 chunk
            if block.block_type == BLOCK_TITLE:
                current_heading = list(block.heading_path)
                continue

            if not (block.markdown or block.content or block.table_html):
                continue  # 空内容块跳过

            block_tokens = count_tokens(block.markdown or block.content)

            # ★ 实证 #15：单块超限必须硬切分。
            #   MinerU 对表格/扫描密集页可能输出上万 token 的巨型文本块
            #   （真实案例：23 块被并成一个 11023 token 的 chunk，超限 4.4 倍），
            #   不切则该 chunk 的 LLM 输出必然被 max_tokens 截断 → 大面积降级兜底。
            if block_tokens > self.max_tokens:
                logger.warning("单块超限（{} token > 上限 {}），已硬切分: block_id={}",
                               block_tokens, self.max_tokens, block.block_id)
                if current:
                    flush()
                for piece in self._split_block(block):
                    piece_tokens = count_tokens(piece.markdown or piece.content)
                    if current and current_tokens + piece_tokens > self.max_tokens:
                        flush()
                    current.append(piece)
                    current_tokens += piece_tokens
                continue

            # 原则2：表格跟随前文（允许为保住上下文而略超上限，
            # 但不得超过 1.2 倍——实证 #15：无界追加曾产生 4.4 倍超限 chunk）
            if block.block_type == BLOCK_TABLE and self.keep_table_with_context and current:
                if current_tokens + block_tokens > self.max_tokens * 1.2:
                    flush()
                current.append(block)
                current_tokens += block_tokens
                if current_tokens > self.max_tokens * 1.2:
                    flush()
                continue

            # 原则3：上下文窗口控制
            if current and current_tokens + block_tokens > self.max_tokens:
                flush()

            current.append(block)
            current_tokens += block_tokens

        flush()

        logger.info(
            "语义分块完成: {} -> {} 个 chunk（max_tokens={}, overlap={:.0%}）",
            document.source_file, len(chunks), self.max_tokens, self.overlap_ratio,
        )
        return chunks

    # ------------------------------------------------------------------ #
    @staticmethod
    def _make_chunk(chunk_index: int, blocks: list[DocumentBlock],
                    heading_path: list[str]) -> Chunk:
        pages = [b.page_number for b in blocks] or [0]
        return Chunk(
            chunk_id=f"CHUNK-{chunk_index:04d}",
            blocks=list(blocks),
            heading_path=list(heading_path or (blocks[0].heading_path if blocks else [])),
            page_range=(min(pages), max(pages)),
            token_count=sum(count_tokens(b.markdown or b.content) for b in blocks),
        )

    # ------------------------------------------------------------------ #
    # 单块硬切分（实证 #15）
    # ------------------------------------------------------------------ #
    def _split_block(self, block: DocumentBlock) -> list[DocumentBlock]:
        """把超限的单块切成若干 ≤ max_tokens 的子块（保留原块的元数据）。"""
        text = block.markdown or block.content or ""

        if block.block_type == BLOCK_TABLE:
            # 表格按"完整的一行"切，避免把 <tr> 从中间切断
            units = _TABLE_ROW_RE.findall(text)
            tail = _TABLE_ROW_RE.sub("", text, count=len(units))
            if tail.strip():
                units.append(tail)
            units = units or [text]
        else:
            units = [m.group(0) for m in _SENTENCE_UNIT_RE.finditer(text) if m.group(0)]

        pieces: list[str] = []
        acc, acc_tokens = "", 0
        for unit in units:
            unit_tokens = count_tokens(unit)
            if unit_tokens > self.max_tokens:            # 无边界的超长单元 → 按 token 硬切
                if acc:
                    pieces.append(acc)
                    acc, acc_tokens = "", 0
                pieces.extend(self._hard_slice(unit, self.max_tokens))
                continue
            if acc and acc_tokens + unit_tokens > self.max_tokens:
                pieces.append(acc)
                acc, acc_tokens = unit, unit_tokens
            else:
                acc += unit
                acc_tokens += unit_tokens
        if acc.strip():
            pieces.append(acc)

        return [
            DocumentBlock(
                block_id=f"{block.block_id}-S{index:02d}",
                block_type=block.block_type,
                content=piece,
                markdown=piece if block.markdown else "",
                page_number=block.page_number,
                heading_path=list(block.heading_path),
                table_html=block.table_html if index == 1 else None,
                block_order=block.block_order,
            )
            for index, piece in enumerate(pieces, start=1)
        ]

    @staticmethod
    def _hard_slice(text: str, budget: int) -> list[str]:
        """无边界超长串按 token 预算硬切（优先用 tokenizer 精确切，退化按字符切）。"""
        if _ENCODER is not None:
            ids = _ENCODER.encode(text)
            return [_ENCODER.decode(ids[i:i + budget]) for i in range(0, len(ids), budget)]
        return [text[i:i + budget] for i in range(0, len(text), budget)]

    def _tail_overlap(self, blocks: list[DocumentBlock]) -> list[DocumentBlock]:
        """原则5：取尾部约 overlap_ratio 的内容作为新 chunk 的重叠部分。

        两条护栏（避免重叠导致 chunk 超限或整块复制）：
        1. 不允许把整个 chunk 都作为重叠——否则会无限重复同一批内容；
        2. 重叠内容本身的 token 数不得超过 max_tokens——否则新 chunk 必然超限。
        """
        if not blocks or self.overlap_ratio <= 0:
            return []
        total = sum(count_tokens(b.markdown or b.content) for b in blocks)
        target = int(total * self.overlap_ratio)
        if target <= 0:
            return []

        tail: list[DocumentBlock] = []
        acc = 0
        for block in reversed(blocks):
            if block.block_type == BLOCK_TABLE:
                continue  # 表格不参与重叠，避免同一表格被重复收纳
            tail.append(block)
            acc += count_tokens(block.markdown or block.content)
            if acc >= target:
                break

        if len(tail) >= len(blocks) or acc >= self.max_tokens:
            return []
        return list(reversed(tail))
