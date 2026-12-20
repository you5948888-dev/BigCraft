"""一致性校验测试（FR-021）。

**0 误报约束**：干净基准样例必须 0 发现；每类违例样例只触发自己的检查类型。
"""

from __future__ import annotations

import pytest

from src.checker.consistency_checker import ConsistencyChecker, _cn_to_number
from src.models.proposal import BidSection


def _section(content: str, title: str = "测试章节") -> BidSection:
    return BidSection(section_id="S001", title=title, level=1, content=content)


# --------------------------------------------------------------------------- #
# 基准样例：0 误报
# --------------------------------------------------------------------------- #
CLEAN_SAMPLE = (
    "本项目投标总报价为 128.50 万元（人民币壹佰贰拾捌万伍仟元整）。\n"
    "其中：应用软件开发 68.50 万元，数据治理服务 35.00 万元，运维服务 25.00 万元。\n"
    "工期要求：自合同签订之日起 180 个日历天内完成验收。\n"
    "交付时间：2026 年 12 月 31 日前完成系统上线并交付使用。\n"
    "报价均为含税价，包含实施、培训与首年运维费用。"
)


def test_clean_sample_has_zero_findings() -> None:
    """基准样例必须 0 发现（FR-021 验收：0 误报）。"""
    report = ConsistencyChecker().check([_section(CLEAN_SAMPLE, "报价与工期")])

    assert report.findings == [], "\n".join(f.message for f in report.findings)
    assert report.passed


def test_empty_and_short_sections_pass() -> None:
    assert ConsistencyChecker().check([_section(""), _section("见附表。")]).findings == []


# --------------------------------------------------------------------------- #
# 逐类违例样例
# --------------------------------------------------------------------------- #
def test_amount_case_mismatch_detected() -> None:
    text = "本投标总报价为 128.50 万元（人民币壹佰贰拾捌万零伍佰元整），包含全部费用。"
    report = ConsistencyChecker().check([_section(text)])

    types = [f.check_type for f in report.findings]
    assert "amount_case" in types
    finding = next(f for f in report.findings if f.check_type == "amount_case")
    assert finding.severity == "critical"
    assert "128" in finding.message or "1,28" in finding.message


def test_amount_case_consistent_not_flagged() -> None:
    text = "本投标总报价为 128.50 万元（人民币壹佰贰拾捌万伍仟元整）。"
    assert ConsistencyChecker().check([_section(text)]).findings == []


def test_amount_sum_mismatch_detected() -> None:
    text = ("投标总价为 100.00 万元。其中：软件开发 60.00 万元，运维服务 30.00 万元，"
            "培训 5.00 万元。")
    report = ConsistencyChecker().check([_section(text)])

    types = [f.check_type for f in report.findings]
    assert "amount_sum" in types                 # 60+30+5=95 ≠ 100


def test_date_conflict_detected() -> None:
    text = ("交付时间：2026 年 12 月 31 日前完成系统上线。"
            "本项目建设完成后，交付时间顺延至 2027 年 3 月 1 日。")
    report = ConsistencyChecker().check([_section(text)])

    types = [f.check_type for f in report.findings]
    assert "date_conflict" in types


def test_duration_conflict_detected() -> None:
    text = "工期要求：自合同签订之日起 180 个日历天。项目实施周期为 90 天。"
    report = ConsistencyChecker().check([_section(text)])

    types = [f.check_type for f in report.findings]
    assert "duration_conflict" in types


def test_missing_unit_detected() -> None:
    text = "本项目报价 1280，包含全部实施费用。"      # 1280 什么？
    report = ConsistencyChecker().check([_section(text)])

    types = [f.check_type for f in report.findings]
    assert "missing_unit" in types


def test_percent_numbers_not_flagged_as_missing_unit() -> None:
    text = "服务费按年度报价 50 万元，质量保证金为报价的 5%。"
    report = ConsistencyChecker().check([_section(text)])

    assert [f for f in report.findings if f.check_type == "missing_unit"] == []


# --------------------------------------------------------------------------- #
# 大写金额转换
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("text,expected", [
    ("壹万元整", 10_000),
    ("壹拾万元整", 100_000),
    ("壹佰贰拾捌万伍仟元整", 1_285_000),
    ("贰佰万元整", 2_000_000),
    ("壹拾贰万叁仟肆佰伍拾陆元", 123_456),
    ("壹亿元整", 100_000_000),
])
def test_cn_to_number(text: str, expected: float) -> None:
    assert _cn_to_number(text) == pytest.approx(expected)


def test_cn_to_number_returns_none_for_garbage() -> None:
    assert _cn_to_number("") is None
    assert _cn_to_number("你好世界") is None        # 非大写金额 → 放弃（0 误报）
