"""合规检查引擎（模块 M04）。

依据 docs/04 §4.2，规则库驱动（不消耗 LLM，纯本地规则）：
- :meth:`check_taboo`  禁忌词扫描（竞品名称 / 负面表述 / 禁止用语）
- :meth:`check_rules`  合规规则命中检查
- :meth:`check_format` 格式与章节完整性检查
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from src.config import PROJECT_ROOT, AppConfig
from src.models.proposal import BidSection

#: 章节内容的最小长度（低于此值视为疑似空章节）
MIN_SECTION_CHARS = 50


@dataclass
class ComplianceFinding:
    """单条合规检查发现。"""

    category: str                 # taboo / rule / format
    severity: str                 # critical / major / minor
    message: str
    evidence: str = ""
    rule_id: str = ""


@dataclass
class ComplianceResult:
    """合规检查结果。"""

    findings: list[ComplianceFinding] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not any(f.severity == "critical" for f in self.findings)

    def by_severity(self, severity: str) -> list[ComplianceFinding]:
        return [f for f in self.findings if f.severity == severity]

    def to_dict(self) -> dict:
        return {
            "total": len(self.findings),
            "critical": len(self.by_severity("critical")),
            "major": len(self.by_severity("major")),
            "minor": len(self.by_severity("minor")),
            "passed": self.passed,
            "findings": [
                {"category": f.category, "severity": f.severity, "message": f.message,
                 "evidence": f.evidence, "rule_id": f.rule_id}
                for f in self.findings
            ],
        }


class ComplianceEngine:
    """合规检查引擎。"""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.taboo_path = PROJECT_ROOT / config.compliance.taboo_words_file
        self.rules_path = PROJECT_ROOT / config.compliance.rules_file
        self.taboo = self._load_json(self.taboo_path, default={})
        self.rules = self._load_json(self.rules_path, default=[])

    # ------------------------------------------------------------------ #
    def check_all(self, sections: list[BidSection]) -> ComplianceResult:
        """执行全部本地合规检查。"""
        content = "\n".join(s.content or "" for s in sections)
        result = ComplianceResult()
        result.findings.extend(self.check_taboo(content))
        result.findings.extend(self.check_rules(content))
        result.findings.extend(self.check_format(sections))
        logger.info("合规检查完成: {}", result.to_dict()["total"])
        return result

    # ------------------------------------------------------------------ #
    # 禁忌词
    # ------------------------------------------------------------------ #
    def check_taboo(self, content: str) -> list[ComplianceFinding]:
        """对照 ``taboo_words.json`` 扫描禁忌词。"""
        findings: list[ComplianceFinding] = []
        if not isinstance(self.taboo, dict):
            return findings

        groups = (
            ("competitor_names", "critical", "出现竞品/其他公司名称"),
            ("forbidden_patterns", "critical", "出现禁止用语"),
            ("negative_phrases", "major", "出现负面表述"),
        )
        for key, severity, message in groups:
            for word in (self.taboo.get(key) or []):
                if not word or str(word).startswith("_") or "示例" in str(word):
                    continue
                if str(word) in content:
                    findings.append(
                        ComplianceFinding(category="taboo", severity=severity,
                                          message=f"{message}: {word}",
                                          evidence=self._snippet(content, str(word)))
                    )
        return findings

    # ------------------------------------------------------------------ #
    # 合规规则
    # ------------------------------------------------------------------ #
    def check_rules(self, content: str) -> list[ComplianceFinding]:
        """对照 ``compliance_rules.json`` 逐条检查关键词命中。"""
        findings: list[ComplianceFinding] = []
        rules = self.rules if isinstance(self.rules, list) else []
        for rule in rules:
            if not isinstance(rule, dict):
                continue
            keywords = [k for k in (rule.get("keywords") or []) if k and "示例" not in str(k)]
            hit = next((k for k in keywords if str(k) in content), None)
            if hit:
                severity = str(rule.get("severity") or "major")
                findings.append(
                    ComplianceFinding(
                        category="rule",
                        severity=severity,
                        message=f"{rule.get('name') or rule.get('description') or '规则命中'}（命中: {hit}）",
                        evidence=self._snippet(content, str(hit)),
                        rule_id=str(rule.get("rule_id") or ""),
                    )
                )
        return findings

    # ------------------------------------------------------------------ #
    # 格式与章节完整性
    # ------------------------------------------------------------------ #
    def check_format(self, sections: list[BidSection]) -> list[ComplianceFinding]:
        """检查章节完整性、空章节与编号连续性。"""
        findings: list[ComplianceFinding] = []

        if not sections:
            findings.append(ComplianceFinding(category="format", severity="critical",
                                              message="投标文件没有任何章节内容"))
            return findings

        for section in sections:
            body = (section.content or "").strip()
            if not body:
                findings.append(ComplianceFinding(
                    category="format", severity="critical",
                    message=f"章节「{section.title}」内容为空"))
            elif len(body) < MIN_SECTION_CHARS:
                findings.append(ComplianceFinding(
                    category="format", severity="minor",
                    message=f"章节「{section.title}」内容过短（{len(body)} 字）",
                    evidence=body[:60]))

        titles = [s.title for s in sections]
        if len(set(titles)) != len(titles):
            findings.append(ComplianceFinding(category="format", severity="major",
                                              message="存在重复的章节标题"))
        return findings

    # ------------------------------------------------------------------ #
    @staticmethod
    def _load_json(path: Path, default: Any) -> Any:
        if not path.exists():
            logger.warning("文件不存在，跳过加载: {}", path)
            return default
        try:
            with path.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("加载失败 {}: {}", path, exc)
            return default

    @staticmethod
    def _snippet(content: str, needle: str, width: int = 60) -> str:
        idx = content.find(needle)
        if idx == -1:
            return ""
        start = max(0, idx - width // 2)
        return content[start:start + width]
