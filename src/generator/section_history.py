"""章节版本差异（FR-056，批次 4-1）。

**为什么需要**：``bid_sections`` 是覆盖式更新——人工修改、单章重生成、整篇重生成
都会把原稿盖掉，"误改"从此不可恢复。快照表 ``bid_section_versions`` 负责留痕，
本模块只做两件确定性的事（零 LLM、无第三方依赖）：

1. ``content_hash``：内容指纹，用于**内容没变就不重复留快照**；
2. ``diff_text``：行级统一差异（``difflib``），供页面展示"这次改了什么"。

不引入"语义化差异"之类需要模型的判断（D38：不猜）。
"""

from __future__ import annotations

import difflib
import hashlib

#: 预览片段长度（页面展示用）
PREVIEW_CHARS = 160


def content_hash(text: str) -> str:
    """内容指纹（sha1 前 16 位）；空内容统一为空串指纹。"""
    return hashlib.sha1((text or "").encode("utf-8")).hexdigest()[:16]


def preview(text: str, limit: int = PREVIEW_CHARS) -> str:
    """单行预览（去掉换行，超长截断并加省略号）。"""
    flat = " ".join((text or "").split())
    return flat if len(flat) <= limit else flat[:limit] + "…"


def _lines(text: str) -> list[str]:
    """按行切分（保留段落结构），空内容返回空列表。"""
    return [line for line in (text or "").splitlines()]


def diff_text(old: str, new: str, context_lines: int = 2,
              max_lines: int = 400) -> dict:
    """行级差异。

    Returns:
        ``{"lines": [...], "added": n, "removed": n, "changed": bool,
        "chars_before": n, "chars_after": n, "delta_chars": n, "truncated": bool}``

        ``lines`` 为统一差异文本（``+``/``-``/`` `` 前缀），页面直接展示；
        超过 ``max_lines`` 时截断并置 ``truncated``（避免整章重写刷屏）。
    """
    before, after = _lines(old), _lines(new)
    full = list(difflib.unified_diff(
        before, after, fromfile="快照", tofile="当前", lineterm="", n=context_lines))
    added = sum(1 for line in full if line.startswith("+") and not line.startswith("+++"))
    removed = sum(1 for line in full if line.startswith("-") and not line.startswith("---"))
    truncated = len(full) > max_lines
    return {
        "lines": full[:max_lines],
        "added": added,
        "removed": removed,
        "changed": content_hash(old) != content_hash(new),
        "chars_before": len(old or ""),
        "chars_after": len(new or ""),
        "delta_chars": len(new or "") - len(old or ""),
        "truncated": truncated,
    }
