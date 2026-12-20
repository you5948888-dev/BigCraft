"""解析结果标准化器（模块 M01）。

将 MinerU 返回的结构化 JSON 转换为系统统一的 :class:`ParsedDocument`：
content_list → DocumentBlock 序列 → **标题推断/切分** → 标注 heading_path → 构建章节树 →
提取项目信息。

**2026-09-15（FR-018，实证 #18）**：真实文档中 MinerU **不返回 title 块**，
标题被当成正文、且与正文挤在同一块（实测 97 块中标题块 = 0），导致
需求点没有章节路径、引用溯源与原文定位全部落空。故新增**标题推断**：

1. 编号模式：``第X章/节``、``1.1`` / ``1.1.1``、``一、``、``（一）``、``附件/附录``、常见章节名；
2. 版式特征：短（≤ 40 字）、行首编号、**无句末标点**；
3. 混块切分：首行是标题、其余是正文 → 拆成「标题块 + 正文块」（页码与顺序保留）；
4. 层级重建：按编号深度构建 heading_tree，并把路径回填给后续正文块；
5. 兜底：标题过少时打 WARN（前端另有显式提示，见页 1，不静默）。
"""

from __future__ import annotations

import re
from typing import Any

from loguru import logger

from src.models.document import (
    BLOCK_TABLE,
    BLOCK_TEXT,
    BLOCK_TITLE,
    DocumentBlock,
    ParsedDocument,
)

# 项目信息提取正则
_RE_PROJECT_NAME = re.compile(r"(?:项目名称|项目名字)[：:]\s*(.+?)(?:\n|$)")
_RE_PROJECT_CODE = re.compile(r"(?:项目编号|招标编号|采购编号)[：:]\s*([A-Za-z0-9\-_（）()]+)")
_RE_BUYER = re.compile(r"(?:招标人|采购人|招标单位)[：:]\s*(.+?)(?:\n|$)")

# 标题层级推断
_RE_CHAPTER = re.compile(r"^第[一二三四五六七八九十百]+[章节]")
_RE_LEVEL3 = re.compile(r"^\d+\.\d+\.\d+")
_RE_LEVEL2 = re.compile(r"^\d+\.\d+")
_RE_CN_LEVEL2 = re.compile(r"^[（(][一二三四五六七八九十]+[）)]")

# --------------------------------------------------------------------------- #
# 标题推断（FR-018）
# --------------------------------------------------------------------------- #
#: 标题长度上限（超过即视为正文）
MAX_TITLE_LEN = 40
#: 句末标点：出现在行尾说明该行是正文
_SENTENCE_END = "。；！？;!?"
#: 标题候选：第X章/节/部分
_RE_TITLE_CHAPTER = re.compile(r"^第[一二三四五六七八九十百零〇0-9]+[章节篇部分]")
#: 标题候选：多级编号（1.1 / 1.1.1 / 3.2.2）
_RE_TITLE_NUMBERED = re.compile(r"^\d{1,2}(?:\.\d{1,2}){1,3}[、.．)）]?\s*\S")
#: 标题候选：单级编号 + 顿号/点（"1、项目概况" / "1. 项目概况"）
_RE_TITLE_NUMBER_BARE = re.compile(r"^\d{1,2}\s*[、.．]\s*\S")
#: 标题候选：中文括号序号（"（一）资格要求"）。
#: 仅限**中文**数字——"（1）"在招标文件中通常是列表项而非标题，误判会污染章节路径。
_RE_TITLE_CN_PAREN = re.compile(r"^[（(][一二三四五六七八九十]{1,3}[）)]\s*\S")
#: 标题候选：中文数字序号（"一、项目概况"）
_RE_TITLE_CN_NUM = re.compile(r"^[一二三四五六七八九十]{1,3}[、.．]\s*\S")
#: 要求句特征词：带编号的"要求句"常长得像标题（如"5.7.1 投标人必须提供以下材料："），
#: 出现这些词即判为正文——标题误判比漏判危害更大（会污染需求点的章节路径）。
_REQUIREMENT_WORDS = (
    "必须", "不得", "禁止", "应当", "严禁", "不予", "不接受", "须提供",
    "不少于", "不低于", "不超过", "不得超过", "提供以下", "满足以下",
)
#: 标题候选：附件/附录/格式
_RE_TITLE_APPENDIX = re.compile(r"^(附件|附录|附表|格式|表[一二三四五六七八九十\d]+)[一二三四五六七八九十\d]*[：:、.．\s]")
#: 标题候选：招投标常见章节名（无编号也必须识别）
_RE_TITLE_KNOWN = re.compile(
    r"^(投标邀请|投标人须知|投标须知|招标公告|项目概况|招标范围|招标内容|"
    r"资格审查|资格要求|投标人资格|评标办法|评审办法|评分标准|评分办法|"
    r"技术要求|技术规格|技术标准|技术方案要求|服务要求|商务要求|"
    r"合同条款|合同主要条款|合同格式|投标文件格式|投标文件编制|"
    r"否决投标|废标条款|无效投标|其他事项|特别说明|补充说明|需求说明)"
)
#: 标题数低于此值时提示"章节结构识别有限"（前端另有显式提示）
MIN_EXPECTED_TITLES = 5


class DocumentStandardizer:
    """MinerU 输出 → ParsedDocument。"""

    def standardize(self, mineru_output: dict[str, Any], source_file: str,
                    doc_id: str | None = None) -> ParsedDocument:
        """执行标准化。

        Args:
            mineru_output: MinerU API 返回的 dict，需含 ``content_list``。
            source_file: 源文件名。
            doc_id: 文档 ID；为空时由文件名生成。
        """
        content_list = mineru_output.get("content_list") or []
        blocks = self._build_blocks(content_list)
        blocks, inferred = self._infer_titles(blocks)          # FR-018：标题推断与混块切分
        native = sum(1 for b in blocks if b.block_type == BLOCK_TITLE)
        if native < MIN_EXPECTED_TITLES:
            logger.warning(
                "章节结构识别有限：{} 共 {} 个标题块（原生 {} + 推断 {}）——"
                "需求点的章节定位可能不完整，请人工核对",
                source_file, native, native - inferred, inferred,
            )
        self._annotate_heading_path(blocks)
        heading_tree = self._build_heading_tree(blocks)
        project_info = self._extract_project_info(blocks)

        doc = ParsedDocument(
            doc_id=doc_id or self._make_doc_id(source_file),
            source_file=source_file,
            total_pages=self._count_pages(content_list, blocks),
            blocks=blocks,
            heading_tree=heading_tree,
            project_info=project_info,
        )
        logger.info(
            "文档标准化完成: {} -> {} 个内容块, {} 页",
            source_file, doc.total_blocks, doc.total_pages,
        )
        return doc

    # ------------------------------------------------------------------ #
    # Step 1：构建内容块
    # ------------------------------------------------------------------ #
    def _build_blocks(self, content_list: list[dict]) -> list[DocumentBlock]:
        blocks: list[DocumentBlock] = []
        for idx, item in enumerate(content_list):
            if not isinstance(item, dict):
                continue
            block_type = str(item.get("type", BLOCK_TEXT))
            markdown = str(item.get("text") or item.get("markdown") or "")
            table_html = item.get("table_body") or item.get("table_html")

            if block_type == BLOCK_TABLE and not markdown and table_html:
                markdown = str(table_html)

            blocks.append(
                DocumentBlock(
                    block_id=f"B-{idx:04d}",
                    block_type=block_type,
                    content=self._strip_markdown(markdown),
                    markdown=markdown,
                    page_number=int(item.get("page_idx", 0) or 0),
                    heading_path=[],
                    table_html=str(table_html) if table_html else None,
                    block_order=idx,
                )
            )
        return blocks

    @staticmethod
    def _strip_markdown(text: str) -> str:
        """Markdown → 纯文本（去常见标记）。"""
        plain = re.sub(r"#{1,6}\s*", "", text)
        plain = re.sub(r"\*\*(.+?)\*\*", r"\1", plain)
        plain = re.sub(r"<[^>]+>", "", plain)
        return plain.strip()

    # ------------------------------------------------------------------ #
    # Step 1.5：标题推断与混块切分（FR-018）
    # ------------------------------------------------------------------ #
    def _infer_titles(self, blocks: list[DocumentBlock]) -> tuple[list[DocumentBlock], int]:
        """识别"被当成正文的标题"，并把混块拆成「标题块 + 正文块」。

        Returns:
            ``(新块序列, 推断出的标题数)``。块 ID 与顺序会重新编号（保证唯一与连续）。
        """
        out: list[DocumentBlock] = []
        inferred = 0

        for block in blocks:
            if block.block_type != BLOCK_TEXT:
                out.append(block)
                continue

            # ① Markdown 形态的标题（``## xxx``）优先识别
            markdown_first, markdown_rest = self._split_first_line(block.markdown or "")
            if markdown_first.lstrip().startswith("#"):
                title_text = self._strip_markdown(markdown_first)
                if title_text:
                    out.append(self._title_block(block, title_text, title_text))
                    inferred += 1
                    remainder = self._strip_markdown(markdown_rest)
                    if remainder:
                        out.append(self._text_block(block, remainder, markdown_rest))
                    continue

            # ② 纯文本首行是否像标题（编号模式 / 版式特征）
            first_line, rest_text = self._split_first_line(block.content or "")
            if not self._looks_like_title(first_line):
                out.append(block)
                continue

            remainder = rest_text.strip()
            out.append(self._title_block(block, first_line.strip(), first_line.strip()))
            inferred += 1
            if remainder:                                   # 混块切分：正文另起一块
                out.append(self._text_block(block, remainder, remainder))

        return self._renumber(out), inferred

    @staticmethod
    def _split_first_line(text: str) -> tuple[str, str]:
        """返回 ``(首行, 其余文本)``；首行会去掉行首空白（保留其余行换行结构）。"""
        lines = (text or "").splitlines()
        if not lines:
            return "", ""
        return lines[0].lstrip(), "\n".join(lines[1:])

    @classmethod
    def _looks_like_title(cls, line: str) -> bool:
        """判断某一行是否像章节标题（严格规则，宁少勿错——错判会污染章节路径）。"""
        text = (line or "").strip()
        if not text or len(text) > MAX_TITLE_LEN:
            return False
        if text[-1] in _SENTENCE_END:                # 以句末标点结尾 → 是正文
            return False
        if any(word in text for word in _REQUIREMENT_WORDS) and not _RE_TITLE_KNOWN.match(text):
            return False                             # "必须/不得…"→ 要求句，不是标题
        if _RE_TITLE_CHAPTER.match(text) or _RE_TITLE_KNOWN.match(text):
            return True
        if _RE_TITLE_APPENDIX.match(text):
            return True
        if _RE_TITLE_NUMBERED.match(text) or _RE_TITLE_NUMBER_BARE.match(text):
            return True
        return bool(_RE_TITLE_CN_PAREN.match(text) or _RE_TITLE_CN_NUM.match(text))

    @staticmethod
    def _title_block(source: DocumentBlock, content: str, markdown: str) -> DocumentBlock:
        return DocumentBlock(
            block_id=source.block_id, block_type=BLOCK_TITLE, content=content,
            markdown=markdown, page_number=source.page_number, heading_path=[],
            table_html=None, block_order=source.block_order,
        )

    @staticmethod
    def _text_block(source: DocumentBlock, content: str, markdown: str) -> DocumentBlock:
        return DocumentBlock(
            block_id=source.block_id, block_type=BLOCK_TEXT, content=content,
            markdown=markdown, page_number=source.page_number, heading_path=[],
            table_html=None, block_order=source.block_order,
        )

    @staticmethod
    def _renumber(blocks: list[DocumentBlock]) -> list[DocumentBlock]:
        """按当前顺序重编块 ID 与顺序号（切分产生的块需要唯一 ID，落库为主键）。"""
        for idx, block in enumerate(blocks):
            block.block_id = f"B-{idx:04d}"
            block.block_order = idx
        return blocks

    # ------------------------------------------------------------------ #
    # Step 2：标注章节路径
    # ------------------------------------------------------------------ #
    def _annotate_heading_path(self, blocks: list[DocumentBlock]) -> None:
        level_stack: dict[int, str] = {}
        for block in blocks:
            if block.block_type == BLOCK_TITLE:
                level = self._guess_heading_level(block.content)
                level_stack[level] = block.content.strip()
                # 清除更深层级
                for deeper in [k for k in level_stack if k > level]:
                    del level_stack[deeper]
                block.heading_path = [level_stack[k] for k in sorted(level_stack)]
            else:
                block.heading_path = [level_stack[k] for k in sorted(level_stack)]

    @staticmethod
    def _guess_heading_level(text: str) -> int:
        """依据标题文本推断层级（1/2/3）。

        - ``第一章`` / ``第X部分`` / 已知章节名（投标须知、技术要求…）→ 1
        - ``第X节`` / ``一、`` / ``1.`` → 2
        - ``1.1`` → 2；``1.1.1`` 及更深 → 3；``（一）`` → 3
        """
        text = (text or "").strip()
        if not text:
            return 2
        head = text[:8]
        if _RE_TITLE_CHAPTER.match(text):
            return 1 if ("章" in head or "部分" in head or "篇" in head) else 2
        if _RE_TITLE_KNOWN.match(text) or _RE_TITLE_APPENDIX.match(text):
            return 1
        numbered = re.match(r"^(\d{1,2}(?:\.\d{1,2}){1,3})", text)
        if numbered:
            depth = numbered.group(1).count(".")       # 1.1 → 1 层点号（标题层级 2）
            return 3 if depth >= 2 else 2
        if _RE_TITLE_NUMBER_BARE.match(text) or _RE_TITLE_CN_NUM.match(text):
            return 2
        if _RE_TITLE_CN_PAREN.match(text) or _RE_CN_LEVEL2.match(text):
            return 3
        if _RE_LEVEL3.match(text):
            return 3
        if _RE_LEVEL2.match(text):
            return 2
        return 2

    # ------------------------------------------------------------------ #
    # Step 3：构建章节树
    # ------------------------------------------------------------------ #
    def _build_heading_tree(self, blocks: list[DocumentBlock]) -> dict:
        root: dict = {"title": "<root>", "level": 0, "children": []}
        stack: list[dict] = [root]

        for block in blocks:
            if block.block_type != BLOCK_TITLE:
                continue
            level = self._guess_heading_level(block.content)
            node = {"title": block.content.strip(), "level": level, "page": block.page_number, "children": []}

            while len(stack) > 1 and stack[-1]["level"] >= level:
                stack.pop()
            stack[-1]["children"].append(node)
            stack.append(node)
        return root

    # ------------------------------------------------------------------ #
    # Step 4：提取项目信息
    # ------------------------------------------------------------------ #
    def _extract_project_info(self, blocks: list[DocumentBlock], scan_limit: int = 20) -> dict:
        """从前 N 个内容块中用正则提取项目基本信息。"""
        head_text = "\n".join(
            (b.markdown or b.content or "") for b in blocks[:scan_limit]
        )
        info: dict[str, str] = {}
        if m := _RE_PROJECT_NAME.search(head_text):
            info["project_name"] = m.group(1).strip()
        if m := _RE_PROJECT_CODE.search(head_text):
            info["project_code"] = m.group(1).strip()
        if m := _RE_BUYER.search(head_text):
            info["buyer_name"] = m.group(1).strip()
        return info

    # ------------------------------------------------------------------ #
    # 辅助
    # ------------------------------------------------------------------ #
    @staticmethod
    def _count_pages(content_list: list[dict], blocks: list[DocumentBlock]) -> int:
        if blocks:
            return max((b.page_number for b in blocks), default=0) + 1
        return len(content_list)

    @staticmethod
    def _make_doc_id(source_file: str) -> str:
        from pathlib import Path

        return Path(source_file).stem or "doc"
