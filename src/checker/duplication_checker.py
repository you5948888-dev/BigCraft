"""查重与原创性检查（FR-016，零 LLM）。

**为什么要做**：招投标里"原创性"是硬要求——技术标若大段照抄其他项目标书或素材库原文，
既可能被认定为**串标/雷同**，也暴露"没有针对本项目作答"。
此前系统完全没有查重能力（FR-016 一直未实现），只能靠人工通读。

**怎么做（确定性算法，不依赖模型）**：

1. **内部重复**：把每个章节切成段落，用**字符 4-gram shingle + Jaccard 相似度**两两比对
   （同一章内 + 跨章节），相似度 ≥ 阈值即报——典型场景是"复制粘贴后忘改"的段落；
2. **外部相似**：与**知识库素材/历史标书**文本比对（可传入 `external_texts`），
   找出"整段照抄素材库原文"的位置；
3. 输出：重复率（重复字符占比）、逐条发现（两处位置 + 相似度 + 证据片段 + 建议）。

**能力边界（必须说清，D38）**：
- 这是**字符串相似度**，不是"抄袭判定"；相似度高不等于抄袭（行业通用表述本来就会重合）；
- **不做语义改写检测**（换词改写查不出来，那需要模型判断且会误伤）；
- 阈值可配置（`compliance.duplication_threshold`），**默认 0.75 偏保守**，宁可少报也不要误报。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from src.config import AppConfig
from src.models.proposal import BidSection

#: shingle 长度（字符）：4 字窗口对中文段落足够稳，且计算量小
SHINGLE_SIZE = 4
#: 默认相似度阈值（高保守：只报"几乎一字不差"的段落）
DEFAULT_THRESHOLD = 0.75
#: 默认最短可比对段落长度（太短的段落（如"详见附件"）没有比对意义）
DEFAULT_MIN_CHARS = 60
#: 参与两两比对的段落上限（防止长文档 O(n²) 爆炸；超出部分只参与比例统计）
MAX_COMPARE_PARAGRAPHS = 400
#: 证据片段长度
EVIDENCE_CHARS = 80


def _shingles(text: str) -> set[str]:
    """字符 n-gram 集合（中文按字切窗，天然处理无空格文本）。"""
    compact = "".join(text.split())
    if len(compact) <= SHINGLE_SIZE:
        return {compact} if compact else set()
    return {compact[i:i + SHINGLE_SIZE] for i in range(len(compact) - SHINGLE_SIZE + 1)}


def similarity(left: str, right: str) -> float:
    """Jaccard 相似度（0~1）：两个段落 shingle 集合的交并比。"""
    a, b = _shingles(left), _shingles(right)
    if not a or not b:
        return 0.0
    return round(len(a & b) / len(a | b), 4)


@dataclass
class DuplicationFinding:
    """单条重复/雷同发现。"""

    kind: str               # internal / external
    similarity: float
    section_title: str
    counterpart: str        # 另一处的位置（章节标题或来源文件）
    evidence: str = ""
    suggestion: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "similarity": self.similarity,
                "section_title": self.section_title, "counterpart": self.counterpart,
                "evidence": self.evidence, "suggestion": self.suggestion}


@dataclass
class DuplicationReport:
    findings: list[DuplicationFinding] = field(default_factory=list)
    checked_sections: int = 0
    checked_paragraphs: int = 0
    total_chars: int = 0
    duplicate_chars: int = 0
    threshold: float = DEFAULT_THRESHOLD

    @property
    def total(self) -> int:
        return len(self.findings)

    @property
    def duplicate_ratio(self) -> float:
        """重复字符占比（%）：重复段落字数 / 全文字数。"""
        if not self.total_chars:
            return 0.0
        return round(self.duplicate_chars / self.total_chars * 100, 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "duplicate_ratio": self.duplicate_ratio,
            "checked_sections": self.checked_sections,
            "checked_paragraphs": self.checked_paragraphs,
            "total_chars": self.total_chars,
            "duplicate_chars": self.duplicate_chars,
            "threshold": self.threshold,
            "findings": [f.to_dict() for f in self.findings],
            "scope_note": ("字符串相似度检查（字符 4-gram + Jaccard）："
                           f"只报相似度 ≥ {self.threshold:.0%} 的段落，"
                           "**不做语义改写检测**，相似不等于抄袭——请人工确认"),
        }


@dataclass
class _Paragraph:
    """参与比对的段落。"""

    section: str
    order: int
    text: str

    @property
    def label(self) -> str:
        return f"{self.section}（第 {self.order} 段）"


class DuplicationChecker:
    """查重与原创性检查器（纯规则，不调用 LLM）。"""

    def __init__(self, config: AppConfig | None = None) -> None:
        compliance = getattr(config, "compliance", None)
        self.threshold = float(getattr(compliance, "duplication_threshold", DEFAULT_THRESHOLD)
                               or DEFAULT_THRESHOLD)
        self.min_chars = int(getattr(compliance, "duplication_min_chars", DEFAULT_MIN_CHARS)
                             or DEFAULT_MIN_CHARS)

    # ------------------------------------------------------------------ #
    def check(self, sections: list[BidSection],
              external_texts: list[dict] | None = None) -> DuplicationReport:
        """检查章节正文的内部重复与（可选）与外部文本的相似段落。

        Args:
            sections: 待检查章节（通常为库中落库章节，含人工修改）。
            external_texts: ``[{"source": 文件名, "text": 内容}]``——素材库/历史标书文本。
        """
        report = DuplicationReport(checked_sections=len(sections), threshold=self.threshold)
        paragraphs = self._collect(sections)
        report.checked_paragraphs = len(paragraphs)
        report.total_chars = sum(len(p.text) for p in paragraphs)

        reported: set[tuple[str, str]] = set()
        self._check_internal(paragraphs, report, reported)
        if external_texts:
            self._check_external(paragraphs, external_texts, report, reported)

        if report.findings:
            logger.info("查重：{} 段参与，命中 {} 处（重复率 {:.2f}%）",
                        report.checked_paragraphs, report.total, report.duplicate_ratio)
        return report

    # ------------------------------------------------------------------ #
    def _collect(self, sections: list[BidSection]) -> list[_Paragraph]:
        """把章节切成可比对段落（过短或纯标题的段落跳过）。"""
        paragraphs: list[_Paragraph] = []
        for section in sections:
            title = section.title or "（无标题章节）"
            for order, raw in enumerate((section.content or "").splitlines(), start=1):
                text = raw.strip()
                # 标题行/表格分隔行/过短行不参与比对
                if len(text) < self.min_chars or text.startswith(("#", "|", "-", "*")):
                    continue
                paragraphs.append(_Paragraph(section=title, order=order, text=text))
        return paragraphs

    def _check_internal(self, paragraphs: list[_Paragraph], report: DuplicationReport,
                        reported: set[tuple[str, str]]) -> None:
        """内部两两比对（只比前 N 段，避免长文档爆炸）。"""
        pool = paragraphs[:MAX_COMPARE_PARAGRAPHS]
        for i, left in enumerate(pool):
            for right in pool[i + 1:]:
                if left.section == right.section and abs(left.order - right.order) <= 1:
                    continue                      # 相邻段落常因换行切分而"天然相似"
                score = similarity(left.text, right.text)
                if score < self.threshold:
                    continue
                key = tuple(sorted((left.label, right.label)))
                if key in reported:
                    continue
                reported.add(key)
                report.findings.append(DuplicationFinding(
                    kind="internal", similarity=score,
                    section_title=left.section, counterpart=right.label,
                    evidence=f"「{left.text[:EVIDENCE_CHARS]}」",
                    suggestion=("两处段落几乎相同：确认是否为复制粘贴后未改写；"
                                "如为通用表述，建议针对本章语境重写")))
                report.duplicate_chars += len(left.text)

    def _check_external(self, paragraphs: list[_Paragraph], external_texts: list[dict],
                        report: DuplicationReport,
                        reported: set[tuple[str, str]]) -> None:
        """与外部文本（素材库/历史标书）比对。"""
        for item in external_texts:
            source = str(item.get("source") or "（未记录来源）")
            text = str(item.get("text") or "")
            if len(text) < self.min_chars:
                continue
            for paragraph in paragraphs:
                score = similarity(paragraph.text, text)
                if score < self.threshold:
                    continue
                key = tuple(sorted((paragraph.label, source)))
                if key in reported:
                    continue
                reported.add(key)
                report.findings.append(DuplicationFinding(
                    kind="external", similarity=score,
                    section_title=paragraph.section, counterpart=f"知识库素材：{source}",
                    evidence=f"「{paragraph.text[:EVIDENCE_CHARS]}」↔「{text[:EVIDENCE_CHARS]}」",
                    suggestion=("与知识库素材高度重合：投标文件应针对本项目改写，"
                                "避免与其他标书/素材雷同")))
                report.duplicate_chars += len(paragraph.text)
