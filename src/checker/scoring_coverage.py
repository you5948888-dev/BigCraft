"""评分点覆盖校验（FR-051 / 批次 3-1，零 LLM）。

**为什么需要它**：技术标的得分来自**评分标准**，而不是需求条数。
系统此前只把评分项提取出来展示，**从不检查"每个评分点在正文里有没有承接"**——
于是出现"需求全响应、评分点没写"的情况时，系统是沉默的。

**做法（零 LLM，可解释、可追溯）**：对每个评分项

1. 从 ``section_name + scoring_factors`` 提取关键词（中文按 2 字以上切分 + 名称二元切分）；
2. **标题命中 = 强覆盖**（章节标题直接对应评分点，如"总体架构"）；
3. **正文命中 = 弱覆盖**（标题没写但正文答到了，需 ≥2 个关键词共现，避免一词巧合成"已覆盖"）；
4. 都没命中 = **未覆盖**（必须显式报出来）。

输出每项的 命中章节 / 命中关键词 / 证据片段，并按分值加权给出覆盖率——
**这是提示性校验，不是评分预测**（口径见 D61）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from src.analyzer.scoring_analyzer import ScoringItem
from src.models.proposal import BidSection

#: 覆盖状态
COVERED = "covered"
PARTIAL = "partial"
MISSING = "missing"

#: 单个关键词最短长度（中文单字命中噪音太大）
MIN_KEYWORD_LEN = 2
#: 正文命中所需的最少关键词数（弱覆盖门槛）
PARTIAL_MIN_HITS = 2
#: 证据片段长度上限
EVIDENCE_CHARS = 160

_SPLIT_RE = re.compile(r"[^\w\u4e00-\u9fa5]+")
#: 评分项名称里"无信息量"的通用词（不能作为区分性关键词）
STOPWORDS = {
    "方案", "能力", "措施", "情况", "内容", "要求", "部分", "项目", "投标", "文件",
    "分", "分。", "说明", "介绍", "描述", "及", "与", "和", "等", "的",
}


@dataclass
class CoverageItem:
    """单个评分项的覆盖结论。"""

    section_name: str
    max_score: float
    factors: list[str] = field(default_factory=list)
    status: str = MISSING
    matched_sections: list[str] = field(default_factory=list)
    matched_keywords: list[str] = field(default_factory=list)
    evidence: str = ""

    @property
    def credit(self) -> float:
        """按分值记的得分权重：强覆盖 1.0 / 弱覆盖 0.5 / 未覆盖 0。"""
        return {COVERED: 1.0, PARTIAL: 0.5}.get(self.status, 0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "section_name": self.section_name,
            "max_score": self.max_score,
            "factors": list(self.factors),
            "status": self.status,
            "status_label": STATUS_LABELS.get(self.status, self.status),
            "matched_sections": list(self.matched_sections),
            "matched_keywords": list(self.matched_keywords),
            "evidence": self.evidence,
            "credit": self.credit,
        }


STATUS_LABELS = {COVERED: "✅ 已覆盖（标题承接）",
                 PARTIAL: "🟠 疑似覆盖（正文提及）",
                 MISSING: "❌ 未覆盖"}


@dataclass
class CoverageReport:
    """整份标书的评分点覆盖报告。"""

    items: list[CoverageItem] = field(default_factory=list)

    @property
    def total_items(self) -> int:
        return len(self.items)

    @property
    def covered(self) -> int:
        return sum(1 for i in self.items if i.status == COVERED)

    @property
    def partial(self) -> int:
        return sum(1 for i in self.items if i.status == PARTIAL)

    @property
    def missing(self) -> int:
        return sum(1 for i in self.items if i.status == MISSING)

    @property
    def total_score(self) -> float:
        return round(sum(i.max_score for i in self.items), 2)

    @property
    def covered_score(self) -> float:
        return round(sum(i.max_score * i.credit for i in self.items), 2)

    @property
    def coverage_rate(self) -> float:
        """按**分值**加权覆盖率（%）：最能反映"丢了多少钱的分"。"""
        if not self.total_score:
            return 0.0
        return round(self.covered_score / self.total_score * 100, 2)

    @property
    def item_rate(self) -> float:
        """按**条数**覆盖率（%）。"""
        if not self.total_items:
            return 0.0
        return round(self.covered / self.total_items * 100, 2)

    def gap_items(self) -> list[CoverageItem]:
        """未覆盖的评分项（按分值从大到小——先补最值钱的）。"""
        return sorted([i for i in self.items if i.status == MISSING],
                      key=lambda i: -i.max_score)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_items": self.total_items,
            "covered": self.covered,
            "partial": self.partial,
            "missing": self.missing,
            "total_score": self.total_score,
            "covered_score": self.covered_score,
            "coverage_rate": self.coverage_rate,
            "item_rate": self.item_rate,
            "items": [i.to_dict() for i in self.items],
        }


class ScoringCoverageChecker:
    """评分点覆盖校验器（纯规则，不调用 LLM）。"""

    def check(self, scoring_items: list[ScoringItem],
              sections: list[BidSection]) -> CoverageReport:
        report = CoverageReport()
        if not scoring_items:
            logger.info("评分点覆盖校验：无评分项（该项目未提取到评分标准）")
            return report

        for item in scoring_items:
            keywords = self._keywords(item)
            if not keywords:
                report.items.append(CoverageItem(
                    section_name=item.section_name, max_score=float(item.max_score or 0),
                    factors=list(item.scoring_factors or []), status=MISSING,
                    evidence="评分项无可提取关键词（需人工核对原文）"))
                continue
            report.items.append(self._match(item, keywords, sections))
        logger.info("评分点覆盖校验完成：{} 项，覆盖率 {}%（{}/{} 分）",
                    report.total_items, report.coverage_rate,
                    report.covered_score, report.total_score)
        return report

    # ------------------------------------------------------------------ #
    def _match(self, item: ScoringItem, keywords: list[str],
               sections: list[BidSection]) -> CoverageItem:
        result = CoverageItem(section_name=item.section_name,
                              max_score=float(item.max_score or 0),
                              factors=list(item.scoring_factors or []))

        # ① 标题命中 → 强覆盖（章节标题就是评分点的直接承接）
        for section in sections:
            title = (section.title or "").strip()
            if not title:
                continue
            hit = [kw for kw in keywords if kw in title]
            if hit:
                result.status = COVERED
                result.matched_sections.append(title)
                result.matched_keywords.extend(hit)
                if not result.evidence:
                    result.evidence = self._evidence(section, hit)
        if result.status == COVERED:
            return self._finalize(result)

        # ② 正文命中（≥2 个关键词共现）→ 弱覆盖
        for section in sections:
            content = section.content or ""
            if not content:
                continue
            hit = [kw for kw in keywords if kw in content]
            if len(hit) >= PARTIAL_MIN_HITS:
                result.status = PARTIAL
                result.matched_sections.append((section.title or "（无标题章节）"))
                result.matched_keywords.extend(hit)
                if not result.evidence:
                    result.evidence = self._evidence(section, hit)
        return self._finalize(result)

    @staticmethod
    def _finalize(result: CoverageItem) -> CoverageItem:
        """去重 + 截断计数（同一章节可能被多次命中）。"""
        result.matched_sections = list(dict.fromkeys(result.matched_sections))[:5]
        result.matched_keywords = list(dict.fromkeys(result.matched_keywords))[:8]
        return result

    @staticmethod
    def _evidence(section: BidSection, keywords: list[str]) -> str:
        """取第一个命中关键词所在的句子作为证据（可回溯到正文）。"""
        content = section.content or ""
        for keyword in keywords:
            position = content.find(keyword)
            if position < 0:
                continue
            start = max(0, position - EVIDENCE_CHARS // 2)
            snippet = content[start:start + EVIDENCE_CHARS].replace("\n", " ").strip()
            return f"[{section.title or '无标题章节'}] …{snippet}…"
        return ""

    # ------------------------------------------------------------------ #
    @staticmethod
    def _keywords(item: ScoringItem) -> list[str]:
        """从评分项名称与评分要素中提取关键词（含名称的二字切分）。"""
        pool: list[str] = []
        name = item.section_name or ""
        pool.extend(_SPLIT_RE.split(name))
        for factor in item.scoring_factors or []:
            pool.extend(_SPLIT_RE.split(str(factor)))
        # 名称按 2~4 字滑窗切分："技术方案完整性" → 技术方案/方案完整/完整性…
        compact = "".join(_SPLIT_RE.split(name))
        for size in (4, 3, 2):
            pool.extend(compact[i:i + size] for i in range(len(compact) - size + 1))

        words: list[str] = []
        for word in pool:
            word = word.strip()
            if len(word) < MIN_KEYWORD_LEN or word in STOPWORDS or word.isdigit():
                continue
            if word not in words:
                words.append(word)
        return words[:30]
