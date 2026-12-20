"""错别字与用字规范检查（FR-061 / 候选 C26，零 LLM）。

**为什么要做**：标书里出现错别字/不规范用字是**评审印象扣分项**，也容易在
"账号/帐号""截至/截止"这类地方显得不专业；而这类问题**人眼通读最容易漏**
（尤其 1.7 万字的成稿）。参考项目（易标）有错别字检查，本轮补上。

**怎么做（词表驱动 + 字符级规则，全部确定性）**：

1. **词表命中**：`knowledge_base/rule/typo_words.json` 的 `typos` 列表
   （`wrong → right`，支持 `severity` 与 `context` 限定）——
   `context` 非空时要求**同一段落**出现上下文词才报，用于放过同形正确用法
   （如"登陆地点"是正确用法，只有"登陆系统"才算错写）；
2. **字符级规则**（`character_rules` 开关）：重复标点、标点前空格、中文后半角标点。

**能力边界（必须说清，D38 不猜）**：这是**词表检查，不是语法/语义纠错**——
未收录的词不会报出，系统**不承诺"查全错别字"**；报告里会写明词表条数，
并把每条发现连**上下文证据**一起给出，由人确认。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from src.config import PROJECT_ROOT, AppConfig
from src.models.proposal import BidSection

#: 默认词表路径（配置未指定时使用）
DEFAULT_TYPO_FILE = PROJECT_ROOT / "knowledge_base" / "rule" / "typo_words.json"

#: 证据片段长度
EVIDENCE_CHARS = 60

#: 字符级规则：正则 → (规则名, 建议)
CHARACTER_RULES: dict[str, tuple[re.Pattern[str], str]] = {
    "repeated_punctuation": (
        re.compile(r"([。，、；：！？])\1+"),
        "删除重复标点（一个位置只保留一个标点）"),
    "space_before_punctuation": (
        re.compile(r"[ \t\u3000]+[。，、；：！？]"),
        "删除标点前的空格"),
    "halfwidth_punctuation_after_chinese": (
        re.compile(r"[\u4e00-\u9fa5][,;:!?]"),
        "中文语境改用全角标点（，；：！？）"),
}

#: 字符级规则严重度（属提示：可能是个人录入习惯，不一定是错）
CHARACTER_SEVERITY = "minor"


@dataclass
class TypoFinding:
    """单条错别字/用字规范发现。"""

    kind: str                   # typo / 字符级规则名
    severity: str               # critical / major / minor
    message: str
    evidence: str = ""
    suggestion: str = ""
    section_title: str = ""
    paragraph: int = 0          # 段落序号（1 基，可回溯定位）

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "severity": self.severity, "message": self.message,
                "evidence": self.evidence, "suggestion": self.suggestion,
                "section_title": self.section_title, "paragraph": self.paragraph}


@dataclass
class TypoReport:
    findings: list[TypoFinding] = field(default_factory=list)
    #: 参与检查的章节数与词表条数（页面写明"检查了什么"，避免"看着像查全了"）
    checked_sections: int = 0
    dict_entries: int = 0

    @property
    def total(self) -> int:
        return len(self.findings)

    @property
    def by_severity(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for finding in self.findings:
            counts[finding.severity] = counts.get(finding.severity, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "by_severity": self.by_severity,
            "checked_sections": self.checked_sections,
            "dict_entries": self.dict_entries,
            "findings": [f.to_dict() for f in self.findings],
            "scope_note": (f"词表驱动检查（词表 {self.dict_entries} 条 + 3 项字符级规则）："
                           "未收录的词不会报出，**不承诺查全**；请结合人工通读"),
        }


class TypoChecker:
    """错别字与用字规范检查器（纯规则，不调用 LLM）。"""

    def __init__(self, config: AppConfig | None = None,
                 word_file: str | Path | None = None) -> None:
        self.config = config
        configured = getattr(getattr(config, "compliance", None), "typo_words_file", "") or ""
        self.word_file = Path(word_file) if word_file else (
            PROJECT_ROOT / configured if configured else DEFAULT_TYPO_FILE)

    # ------------------------------------------------------------------ #
    def check(self, sections: list[BidSection]) -> TypoReport:
        report = TypoReport(checked_sections=len(sections))
        words, char_rules = self._load_words()
        report.dict_entries = len(words)

        for section in sections:
            title = section.title or "（无标题章节）"
            for index, paragraph in enumerate((section.content or "").splitlines(), start=1):
                if not paragraph.strip():
                    continue
                self._check_words(paragraph, title, index, words, report)
                self._check_characters(paragraph, title, index, char_rules, report)

        if report.findings:
            logger.info("错别字检查：{} 处（{}）", report.total, report.by_severity)
        return report

    # ------------------------------------------------------------------ #
    def _check_words(self, paragraph: str, title: str, index: int,
                     words: list[dict[str, Any]], report: TypoReport) -> None:
        for entry in words:
            wrong = entry["wrong"]
            position = paragraph.find(wrong)
            if position < 0:
                continue
            contexts = entry.get("context") or []
            if contexts and not any(word in paragraph for word in contexts):
                continue                      # 同形正确用法（如"登陆地点"）→ 不报
            excludes = entry.get("exclude_context") or []
            if excludes and any(phrase in paragraph for phrase in excludes):
                # 反例守卫（实证 #28 复核）：如"截止时间/截止日期"是**正确用法**，
                # 只有"截止2026年…"才是错写——光靠 context 会误报，必须能排除。
                continue
            report.findings.append(TypoFinding(
                kind="typo", severity=entry.get("severity", "major"),
                message=f"“{wrong}”应为“{entry['right']}”"
                        + (f"（{entry['note']}）" if entry.get("note") else ""),
                evidence=self._evidence(paragraph, position, len(wrong)),
                suggestion=f"改写为“{entry['right']}”",
                section_title=title, paragraph=index))

    def _check_characters(self, paragraph: str, title: str, index: int,
                          enabled: dict[str, bool], report: TypoReport) -> None:
        for rule_name, enabled_flag in enabled.items():
            if not enabled_flag:
                continue
            rule = CHARACTER_RULES.get(rule_name)
            if rule is None:
                continue
            pattern, suggestion = rule
            match = pattern.search(paragraph)
            if match is None:
                continue
            report.findings.append(TypoFinding(
                kind=rule_name, severity=CHARACTER_SEVERITY,
                message=f"用字规范：{suggestion.split('（')[0]}——命中“{match.group(0)[:12]}”",
                evidence=self._evidence(paragraph, match.start(), len(match.group(0))),
                suggestion=suggestion, section_title=title, paragraph=index))

    # ------------------------------------------------------------------ #
    @staticmethod
    def _evidence(paragraph: str, position: int, length: int) -> str:
        start = max(0, position - EVIDENCE_CHARS // 2)
        end = min(len(paragraph), position + length + EVIDENCE_CHARS // 2)
        return f"…{paragraph[start:end]}…"

    def _load_words(self) -> tuple[list[dict[str, Any]], dict[str, bool]]:
        """读取词表与字符级规则开关；文件缺失/非法时**如实降级为空表**（不静默猜）。"""
        try:
            data = json.loads(self.word_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("错别字词表不可用（{}）：{}", self.word_file, exc)
            return [], {}
        if not isinstance(data, dict):
            return [], {}

        words: list[dict[str, Any]] = []
        for item in data.get("typos") or []:
            if not isinstance(item, dict):
                continue
            wrong, right = str(item.get("wrong") or ""), str(item.get("right") or "")
            if wrong and right:
                words.append({"wrong": wrong, "right": right,
                              "severity": str(item.get("severity") or "major"),
                              "note": str(item.get("note") or ""),
                              "context": [str(c) for c in (item.get("context") or [])],
                              "exclude_context": [str(c) for c in
                                                  (item.get("exclude_context") or [])]})
        rules_cfg = data.get("character_rules") or {}
        enabled = {name: name in rules_cfg for name in CHARACTER_RULES}
        return words, enabled
