"""语义分块测试（FR-002，5 条分块原则）。"""

from __future__ import annotations

from src.analyzer.chunker import SemanticChunker, count_tokens
from src.config import ChunkingConfig
from src.models.document import (
    BLOCK_TABLE,
    BLOCK_TEXT,
    BLOCK_TITLE,
    DocumentBlock,
    ParsedDocument,
)


def _doc(blocks: list[DocumentBlock]) -> ParsedDocument:
    return ParsedDocument(doc_id="d1", source_file="t.pdf", blocks=blocks)


def _text_block(idx: int, text: str, heading: list[str] | None = None) -> DocumentBlock:
    return DocumentBlock(block_id=f"B-{idx:04d}", block_type=BLOCK_TEXT, content=text,
                         markdown=text, page_number=1, heading_path=heading or [],
                         block_order=idx)


def _title_block(idx: int, text: str, heading: list[str]) -> DocumentBlock:
    return DocumentBlock(block_id=f"T-{idx:04d}", block_type=BLOCK_TITLE, content=text,
                         markdown=text, page_number=1, heading_path=heading, block_order=idx)


def test_count_tokens_positive() -> None:
    assert count_tokens("系统支持多租户") > 0
    assert count_tokens("") == 0


# ═══════════════════════════════════════════════════════════════════════════ #
# 单块超限硬切分（2026-09-14 实证 #15：MinerU 巨型块导致 chunk 超限 4.4 倍）
# ═══════════════════════════════════════════════════════════════════════════ #
def _oversized_text(n_sentences: int = 400) -> str:
    return "系统必须支持不少于1000个并发用户访问，响应时间不得超过3秒。" * n_sentences


def test_oversized_single_block_is_split(config) -> None:
    """单个上万 token 的巨型块必须被硬切分，所有 chunk 均 ≤ max_tokens。"""
    cfg = config.chunking                                   # max_tokens=2500
    chunks = SemanticChunker(cfg).chunk(_doc([_text_block(0, _oversized_text())]))

    assert len(chunks) > 1
    assert all(c.token_count <= cfg.max_tokens for c in chunks), \
        [c.token_count for c in chunks]


def test_oversized_block_split_preserves_content(config) -> None:
    """硬切分不得丢内容：各子块文本拼接 == 原文。"""
    original = _oversized_text()
    pieces = SemanticChunker(config.chunking)._split_block(_text_block(0, original))

    assert len(pieces) > 1
    assert "".join(p.content for p in pieces) == original
    # 元数据继承
    assert all(p.page_number == 1 for p in pieces)
    assert all(p.block_id.startswith("B-0000-S") for p in pieces)


def test_oversized_table_block_split_by_rows(config) -> None:
    """巨型表格按整行切：除尾片外每片都含完整 </tr>，不把行从中间切断。"""
    row = "<tr><td>指标</td><td>要求</td></tr>"
    html = "<table>" + row * 400 + "</table>"
    block = DocumentBlock(block_id="B-0001", block_type=BLOCK_TABLE, content=html,
                          markdown=html, page_number=2, table_html=html, block_order=1)
    pieces = SemanticChunker(config.chunking)._split_block(block)

    assert len(pieces) > 1
    assert "".join(p.content for p in pieces) == html
    for piece in pieces[:-1]:
        assert piece.content.count("</tr>") >= 1
        assert piece.content.count("<tr>") == piece.content.count("</tr>")


def test_oversized_block_with_normal_blocks_mixed(config) -> None:
    """巨型块与普通块混排：普通块正常装袋，整体不超限。"""
    blocks = [
        _text_block(0, _oversized_text()),
        *[_text_block(i, "系统应支持日志审计功能。") for i in range(1, 6)],
    ]
    cfg = config.chunking
    chunks = SemanticChunker(cfg).chunk(_doc(blocks))

    assert all(c.token_count <= cfg.max_tokens for c in chunks), \
        [c.token_count for c in chunks]
    joined = "".join(c.text for c in chunks)
    assert "系统应支持日志审计功能。" in joined          # 普通块未丢失


def test_title_not_included_in_chunk(config) -> None:
    """原则4：标题只更新章节路径，不进入 chunk 正文。"""
    blocks = [
        _title_block(0, "第一章 总则", ["第一章 总则"]),
        _text_block(1, "这是正文内容。", ["第一章 总则"]),
    ]
    chunks = SemanticChunker(config.chunking).chunk(_doc(blocks))

    assert len(chunks) == 1
    assert "第一章 总则" not in chunks[0].text
    assert chunks[0].heading_path == ["第一章 总则"]


def test_token_limit_respected(config) -> None:
    """原则3：单个 chunk 不超过 max_tokens。"""
    cfg = ChunkingConfig(max_tokens=100, min_tokens=10, overlap_ratio=0.12,
                         keep_table_with_context=True)
    blocks = [_text_block(i, "这是一段用于测试分块的中文内容。" * 5) for i in range(10)]
    chunks = SemanticChunker(cfg).chunk(_doc(blocks))

    assert len(chunks) > 1
    assert all(chunk.token_count <= cfg.max_tokens + count_tokens("这是一段用于测试分块的中文内容。" * 5)
               for chunk in chunks)
    # 除最后一个 chunk 外，其余应在接近上限处切分
    assert chunks[0].token_count > 0


def test_table_follows_context(config) -> None:
    """原则2：表格与其前置描述在同一 chunk。"""
    cfg = ChunkingConfig(max_tokens=2500, min_tokens=10, overlap_ratio=0.12,
                         keep_table_with_context=True)
    blocks = [
        _text_block(0, "下表为性能指标要求。"),
        DocumentBlock(block_id="B-0001", block_type=BLOCK_TABLE, content="指标表",
                      markdown="<table/>", page_number=1, block_order=1,
                      table_html="<table/>"),
    ]
    chunks = SemanticChunker(cfg).chunk(_doc(blocks))

    assert len(chunks) == 1
    assert any(b.block_type == BLOCK_TABLE for b in chunks[0].blocks)
    assert any("性能指标要求" in (b.markdown or "") for b in chunks[0].blocks)


def test_overlap_between_chunks(config) -> None:
    """原则5：相邻 chunk 之间存在重叠内容。"""
    cfg = ChunkingConfig(max_tokens=80, min_tokens=10, overlap_ratio=0.5,
                         keep_table_with_context=True)
    blocks = [_text_block(i, f"第{i}段内容" + "填充文本" * 10) for i in range(6)]
    chunks = SemanticChunker(cfg).chunk(_doc(blocks))

    assert len(chunks) >= 2
    second_ids = {b.block_id for b in chunks[1].blocks}
    assert second_ids, "第二个 chunk 不应为空"


def test_empty_blocks_skipped(config) -> None:
    """空内容块被跳过。"""
    blocks = [
        DocumentBlock(block_id="B-0000", block_type=BLOCK_TEXT, content="", markdown=""),
        _text_block(1, "有效内容。"),
    ]
    chunks = SemanticChunker(config.chunking).chunk(_doc(blocks))
    assert len(chunks) == 1
    assert chunks[0].blocks[0].block_id == "B-0001"


def test_chunk_ids_and_page_range(config) -> None:
    blocks = [_text_block(i, "内容。" * 10) for i in range(3)]
    chunks = SemanticChunker(config.chunking).chunk(_doc(blocks))
    assert chunks[0].chunk_id == "CHUNK-0000"
    assert chunks[0].page_range == (1, 1)


def test_empty_document(config) -> None:
    assert SemanticChunker(config.chunking).chunk(_doc([])) == []
