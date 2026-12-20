"""标书一致性校验器（模块 M04 扩展，FR-021）。

对**已生成的方案正文**做确定性一致性检查（零 LLM），五类：

1. ``amount_case``   金额大小写不一致（同句内大写金额与阿拉伯金额不等）；
2. ``amount_sum``    总价与分项之和不符（同一章节内）；
3. ``date_conflict`` 日期矛盾（同章节内"交付/完成/上线/竣工/验收"出现两个不同日期）；
4. ``duration_conflict`` 工期/服务期前后不一（同章节内出现多个不同数值）；
5. ``missing_unit``  金额数字缺单位（"报价 1200"——1200 什么？）。

**0 误报约束（FR-021 验收）**：所有规则只在能**可靠解析**时才产生发现——
大写金额转换失败、金额/日期缺上下文关键词时一律跳过（宁漏报可疑项，不误报）。
基准样例：`tests/test_consistency_checker.py` 内置干净样例（0 发现）与逐类违例样例。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from loguru import logger

from src.models.proposal import BidSection

# --------------------------------------------------------------------------- #
# 中文大写金额
# --------------------------------------------------------------------------- #
_CN_DIGITS = {"零": 0, "壹": 1, "贰": 2, "叁": 3, "肆": 4,
              "伍": 5, "陆": 6, "柒": 7, "捌": 8, "玖": 9}
_CN_UNITS = {"拾": 10, "佰": 100, "仟": 1000}
_CN_BIG = {"万": 10_000, "亿": 100_000_000}

#: 大写金额片段（以首个大写数字开头，至 元/圆/整 或非大写字符止）
_CN_AMOUNT_RE = re.compile(r"[壹贰叁肆伍陆柒捌玖][零壹贰叁肆伍陆柒捌玖拾佰仟万亿]*[元圆]?")
_ARABIC_WAN_RE = re.compile(r"(\d+(?:\.\d+)?)\s*万元")
_ARABIC_YUAN_RE = re.compile(r"(\d{4,}(?:\.\d+)?)\s*元")

#: 金额语境词（数字必须挨着它们才算"金额"，防误报普通数字）
_MONEY_CONTEXT_RE = re.compile(
    r"(?:报价|总价|总报价|报价总额|金额|费用|价格|投资|预算|单价|合价)"
    r"[（(]?[含税]?[）)]?[为：:]?\s*(\d{3,}(?:\.\d+)?)"
)
#: 金额后缺单位：数字后紧跟的不是 万元/元/亿/％/%/万
_MISSING_UNIT_RE = re.compile(
    r"(?:报价|金额|费用|价格|投资|预算)[：:]?\s*(\d{3,}(?:\.\d+)?)"
    r"(?!\s*(?:万元|元|亿|万|％|%))"
)
_DATE_RE = re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日")
#: 日期语境词（分组：同一族出现两个不同日期才叫矛盾）
_DATE_CONTEXTS = ("交付", "完成", "上线", "竣工", "验收", "到货")
_DURATION_RE = re.compile(r"(\d+)\s*(?:个)?\s*(日历天|个工作日|天|个月)")
_DURATION_CONTEXT = ("工期", "建设周期", "服务期", "实施周期", "交付周期", "运维期")


@dataclass
class ConsistencyFinding:
    """单条一致性发现。"""

    check_type: str          # amount_case / amount_sum / date_conflict / duration_conflict / missing_unit
    severity: str            # critical / warning
    message: str
    evidence: str = ""
    section_title: str = ""
    suggestion: str = ""

    def to_dict(self) -> dict:
        return {
            "check_type": self.check_type, "severity": self.severity,
            "message": self.message, "evidence": self.evidence,
            "section_title": self.section_title, "suggestion": self.suggestion,
        }


@dataclass
class ConsistencyReport:
    findings: list[ConsistencyFinding] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not any(f.severity == "critical" for f in self.findings)

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "total": len(self.findings),
            "findings": [f.to_dict() for f in self.findings],
        }


def _cn_to_number(text: str) -> float | None:
    """中文大写金额 → 数值（元）。解析不了返回 None（调用方跳过，保证 0 误报）。"""
    total, section, digit = 0, 0, 0
    for ch in text:
        if ch in _CN_DIGITS:
            digit = _CN_DIGITS[ch]
        elif ch in _CN_UNITS:
            section += (digit or 1) * _CN_UNITS[ch]
            digit = 0
        elif ch in _CN_BIG:
            section = (section + digit) * _CN_BIG[ch]
            total += section
            section = digit = 0
        elif ch in ("元", "圆", "整"):
            break
        else:
            return None                      # 出现无法识别的字符 → 放弃
    if total == section == digit == 0:
        return None
    return float(total + section + digit)


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"[。；；\n]", text or "") if s.strip()]


class ConsistencyChecker:
    """一致性校验器（纯规则，不调用 LLM）。"""

    def check(self, sections: list[BidSection]) -> ConsistencyReport:
        report = ConsistencyReport()
        for section in sections:
            text = section.content or ""
            if not text.strip():
                continue
            title = section.title or section.section_id
            self._check_amount_case(text, title, report)
            self._check_amount_sum(text, title, report)
            self._check_dates(text, title, report)
            self._check_durations(text, title, report)
            self._check_missing_unit(text, title, report)
        if report.findings:
            logger.warning("一致性校验发现 {} 处问题", len(report.findings))
        return report

    # ------------------------------------------------------------------ #
    def _check_amount_case(self, text: str, title: str, report: ConsistencyReport) -> None:
        """同句内大写金额与阿拉伯金额必须一致（两者都可解析时）。"""
        for sentence in _sentences(text):
            cn_match = _CN_AMOUNT_RE.search(sentence)
            if not cn_match:
                continue
            cn_value = _cn_to_number(cn_match.group(0))
            if cn_value is None or cn_value <= 0:
                continue
            wan = _ARABIC_WAN_RE.search(sentence)
            yuan = _ARABIC_YUAN_RE.search(sentence)
            arabic = None
            if wan:
                arabic = float(wan.group(1)) * 10_000
            elif yuan:
                arabic = float(yuan.group(1))
            if arabic is None or arabic <= 0:
                continue
            if abs(cn_value - arabic) > 0.01:
                report.findings.append(ConsistencyFinding(
                    check_type="amount_case",
                    severity="critical",
                    message=(f"金额大小写不一致：大写约 {cn_value:,.0f} 元，"
                             f"阿拉伯数字约 {arabic:,.0f} 元"),
                    evidence=sentence.strip()[:120],
                    section_title=title,
                    suggestion="以大写金额为准核对并改正阿拉伯数字（或反之），两处必须一致",
                ))

    def _check_amount_sum(self, text: str, title: str, report: ConsistencyReport) -> None:
        """同章节内"总价"与各分项金额之和必须一致。"""
        total_match = re.search(
            r"(?:投标总价|总报价|报价总额|总价)[为：:]?\s*(\d+(?:\.\d+)?)\s*万元", text)
        if not total_match:
            return
        total = float(total_match.group(1))
        parts = [float(m.group(1)) for m in _ARABIC_WAN_RE.finditer(text)]
        # 分项 = 除总价本身之外的全部万元金额
        parts = [v for v in parts if abs(v - total) > 1e-9]
        if len(parts) < 2:                       # 分项不足两条时不判定（信息不足）
            return
        if abs(sum(parts) - total) > 0.01:
            report.findings.append(ConsistencyFinding(
                check_type="amount_sum",
                severity="warning",
                message=(f"分项金额之和（{sum(parts):,.2f} 万元）"
                         f"与总价（{total:,.2f} 万元）不一致"),
                evidence=total_match.group(0),
                section_title=title,
                suggestion="逐项核对分项报价，确保合计等于投标总价（含税口径一致）",
            ))

    def _check_dates(self, text: str, title: str, report: ConsistencyReport) -> None:
        """同章节内同一日期语境词（交付/完成/…）出现两个不同日期 → 矛盾。"""
        for context in _DATE_CONTEXTS:
            dates: set[str] = set()
            for match in _DATE_RE.finditer(text):
                left = text[max(0, match.start() - 16): match.start()]
                if context in left:
                    dates.add(match.group(0))
            if len(dates) > 1:
                report.findings.append(ConsistencyFinding(
                    check_type="date_conflict",
                    severity="warning",
                    message=f"「{context}」相关日期前后不一：{'、'.join(sorted(dates))}",
                    evidence=f"{context}…",
                    section_title=title,
                    suggestion="统一该语境下的日期承诺（全文检索同名关键词逐一核对）",
                ))

    def _check_durations(self, text: str, title: str, report: ConsistencyReport) -> None:
        """同章节内工期/服务期出现多个不同数值 → 前后不一。"""
        values: set[str] = set()
        for match in _DURATION_RE.finditer(text):
            left = text[max(0, match.start() - 16): match.start()]
            if any(word in left for word in _DURATION_CONTEXT):
                values.add(match.group(0).replace(" ", ""))
        if len(values) > 1:
            report.findings.append(ConsistencyFinding(
                check_type="duration_conflict",
                severity="warning",
                message=f"工期/服务期前后不一：{'、'.join(sorted(values))}",
                evidence="、".join(sorted(values)),
                section_title=title,
                suggestion="统一工期/服务期口径（注意“日历天”与“工作日”的区别）",
            ))

    def _check_missing_unit(self, text: str, title: str, report: ConsistencyReport) -> None:
        """金额语境词后跟裸数字（无单位）→ 提示补单位。"""
        for match in _MISSING_UNIT_RE.finditer(text):
            report.findings.append(ConsistencyFinding(
                check_type="missing_unit",
                severity="warning",
                message=f"金额缺少单位：{match.group(0)[:40]}",
                evidence=match.group(0),
                section_title=title,
                suggestion="补全金额单位（万元/元），避免评标歧义",
            ))
