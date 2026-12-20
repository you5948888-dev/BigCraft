"""合规检查模块测试（模块 M04，FR-009 / FR-005）。

覆盖 P0 缺口：ResponseChecker 双重策略、ComplianceEngine、QualityAssessor。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.checker import ComplianceEngine, QualityAssessor, ResponseChecker
from src.checker.response_checker import (
    THRESHOLD_PARTIAL,
    THRESHOLD_RESPONDED,
)
from src.generator.prompt_builder import PromptBuilder
from src.models.proposal import (
    RESPONSE_FULLY,
    RESPONSE_NOT,
    RESPONSE_PARTIALLY,
    BidSection,
)


@pytest.fixture()
def checker(config, fake_router) -> ResponseChecker:
    return ResponseChecker(config, fake_router, PromptBuilder())


# ═══════════════════════════════════════════════════════════════════════════ #
# 第一层：关键词快速扫描
# ═══════════════════════════════════════════════════════════════════════════ #
def test_keyword_scan_high_match() -> None:
    verdict = ResponseChecker.keyword_scan(
        "系统应支持多租户管理", "本方案采用多租户架构，系统支持多租户管理功能。")
    assert verdict.verdict == "likely_responded"
    assert verdict.ratio >= THRESHOLD_RESPONDED
    assert verdict.matched


def test_keyword_scan_no_match() -> None:
    verdict = ResponseChecker.keyword_scan("系统应支持多租户管理", "本项目组织架构如下。")
    assert verdict.verdict == "likely_missed"
    assert verdict.ratio < THRESHOLD_PARTIAL


def test_keyword_scan_empty_requirement() -> None:
    verdict = ResponseChecker.keyword_scan("", "任意方案内容")
    assert verdict.verdict == "likely_missed"
    assert verdict.ratio == 0.0


def test_keyword_scan_thresholds_are_ordered() -> None:
    assert THRESHOLD_PARTIAL < THRESHOLD_RESPONDED


def test_extract_keywords_filters_stopwords() -> None:
    keywords = ResponseChecker.extract_keywords("系统应支持多租户管理")
    assert "系统" not in keywords          # 停用词
    assert "支持" not in keywords          # 停用词
    assert "租户" in keywords
    assert all(len(k) >= 2 for k in keywords)


def test_extract_keywords_english() -> None:
    keywords = ResponseChecker.extract_keywords("采用 Redis Cluster 部署")
    assert "redis" in keywords             # 英文统一小写


# ═══════════════════════════════════════════════════════════════════════════ #
# 第二、三层：LLM 检查 + 合并
# ═══════════════════════════════════════════════════════════════════════════ #
def _llm_payload() -> dict:
    return {
        "check_results": [
            {"req_id": "P0001-REQ-001", "response_status": RESPONSE_FULLY,
             "evidence": "并发能力达到2000", "suggestion": ""},
            {"req_id": "P0001-REQ-002", "response_status": RESPONSE_FULLY,
             "evidence": "支持多租户", "suggestion": ""},
            {"req_id": "P0001-REQ-003", "response_status": RESPONSE_NOT,
             "issue": "未找到响应内容", "suggestion": "补充响应时间说明"},
        ]
    }


def test_check_merges_llm_and_keyword(checker, fake_router,
                                      sample_requirements, sample_sections) -> None:
    fake_router.json_result = _llm_payload()
    report = checker.check(sample_requirements, sample_sections, use_llm=True)

    assert report.total_requirements == len(sample_requirements)
    # REQ-001/002 由 LLM 判定为完全响应；REQ-004 由关键词扫描判定为完全响应
    assert report.fully_responded == 3
    assert report.partially_responded == 0
    assert report.not_responded == 1
    assert report.response_rate > 0

    by_id = {r["req_id"]: r for r in report.check_results}
    assert by_id["P0001-REQ-001"]["source"] == "llm"
    assert by_id["P0001-REQ-001"]["response_status"] == RESPONSE_FULLY
    # LLM 未覆盖的需求由关键词扫描补齐
    assert by_id["P0001-REQ-004"]["source"] == "keyword"


def test_check_critical_gaps_only_must(checker, fake_router,
                                       sample_requirements, sample_sections) -> None:
    """关键缺口 = MUST 级且未达完全响应。"""
    fake_router.json_result = _llm_payload()
    report = checker.check(sample_requirements, sample_sections, use_llm=True)

    must_ids = {r.req_id for r in sample_requirements if r.mandatory_level == "MUST"}
    assert "P0001-REQ-003" in report.critical_gaps          # MUST 且 not_responded
    assert set(report.critical_gaps) <= must_ids


def test_check_partially_responded_counts_as_gap(checker, fake_router,
                                                 sample_requirements, sample_sections) -> None:
    """从严口径：MUST 级「部分响应」也计入关键缺口。"""
    fake_router.json_result = {
        "check_results": [{"req_id": "P0001-REQ-001", "response_status": RESPONSE_PARTIALLY}]
    }
    report = checker.check(sample_requirements, sample_sections, use_llm=True)

    assert report.partially_responded >= 1
    assert "P0001-REQ-001" in report.critical_gaps


def test_check_without_llm(checker, sample_requirements, sample_sections) -> None:
    """关闭 LLM 时全部由关键词扫描判定。"""
    report = checker.check(sample_requirements, sample_sections, use_llm=False)

    assert report.total_requirements == len(sample_requirements)
    assert all(item["source"] == "keyword" for item in report.check_results)
    assert report.overall_assessment


def test_check_llm_failure_falls_back(checker, sample_requirements, sample_sections) -> None:
    """LLM 抛异常时退回关键词结果，不中断检查。"""
    class _Boom:
        def check_compliance(self, system_prompt, user_prompt):
            raise RuntimeError("LLM 不可用")

    fallback = ResponseChecker(checker.config, _Boom(), PromptBuilder())
    report = fallback.check(sample_requirements, sample_sections, use_llm=True)

    assert report.total_requirements == len(sample_requirements)
    assert all(item["source"] == "keyword" for item in report.check_results)


def test_check_reports_keyword_verdict_for_traceability(checker, fake_router,
                                                        sample_requirements,
                                                        sample_sections) -> None:
    fake_router.json_result = _llm_payload()
    report = checker.check(sample_requirements, sample_sections, use_llm=True)
    assert all("keyword_verdict" in item and "keyword_ratio" in item
               for item in report.check_results)


def test_check_empty_inputs(checker) -> None:
    report = checker.check([], [], use_llm=True)
    assert report.total_requirements == 0
    assert report.response_rate == 0


# ═══════════════════════════════════════════════════════════════════════════ #
# ComplianceEngine（规则库驱动，纯本地）
# ═══════════════════════════════════════════════════════════════════════════ #
def test_compliance_engine_pass(config, sample_sections) -> None:
    result = ComplianceEngine(config).check_all(sample_sections)
    assert result.passed


def test_compliance_engine_detects_negative_phrase(config) -> None:
    """禁忌词表命中 → major（不阻断通过，但必须报出）。"""
    sections = [BidSection(section_id="S1", title="方案", level=1,
                           content="我方无法满足该要求，不能提供相关承诺。")]
    result = ComplianceEngine(config).check_all(sections)

    taboo = [f for f in result.findings if f.category == "taboo"]
    assert taboo, "负面表述未被识别"
    assert all(f.severity == "major" for f in taboo)
    assert result.passed is True          # major 不构成 critical 阻断
    assert len(result.by_severity("major")) >= 2


def test_compliance_engine_detects_empty_section(config) -> None:
    sections = [BidSection(section_id="S1", title="空章节", level=1, content="")]
    result = ComplianceEngine(config).check_all(sections)

    assert any(f.severity == "critical" and "内容为空" in f.message for f in result.findings)


def test_compliance_engine_detects_short_section(config) -> None:
    sections = [BidSection(section_id="S1", title="短章节", level=1, content="很短")]
    result = ComplianceEngine(config).check_all(sections)
    assert any(f.severity == "minor" and "过短" in f.message for f in result.findings)


def test_compliance_engine_detects_duplicate_titles(config) -> None:
    long_text = "内容" * 40
    sections = [
        BidSection(section_id="S1", title="重复标题", level=1, content=long_text),
        BidSection(section_id="S2", title="重复标题", level=1, content=long_text),
    ]
    result = ComplianceEngine(config).check_all(sections)
    assert any("重复的章节标题" in f.message for f in result.findings)


def test_compliance_engine_no_sections(config) -> None:
    result = ComplianceEngine(config).check_all([])
    assert not result.passed
    assert any("没有任何章节内容" in f.message for f in result.findings)


def test_compliance_engine_to_dict(config, sample_sections) -> None:
    payload = ComplianceEngine(config).check_all(sample_sections).to_dict()
    assert set(payload) == {"total", "critical", "major", "minor", "passed", "findings"}


def test_compliance_engine_missing_rule_file(config, tmp_path: Path) -> None:
    """规则文件缺失时应降级为空规则，而不是崩溃。"""
    from dataclasses import replace

    compliance_cfg = replace(config.compliance,
                             rules_file="knowledge_base/rule/__not_exist__.json")
    bad = replace(config, compliance=compliance_cfg)
    engine = ComplianceEngine(bad)
    assert engine.rules == []


# ═══════════════════════════════════════════════════════════════════════════ #
# QualityAssessor（模拟评标）
# ═══════════════════════════════════════════════════════════════════════════ #
def test_quality_assessor_parses_report(config, fake_router, sample_sections) -> None:
    fake_router.json_result = {
        "scores": [{"section": "技术方案完整性", "score": 12.0, "max": 15.0,
                    "comment": "缺少部分细节"}],
        "total_score": 62.0,
        "max_total": 80.0,
        "improvement_suggestions": ["补充性能指标实测数据"],
    }
    report = QualityAssessor(config, fake_router, PromptBuilder()).assess(sample_sections)

    assert report.total_score == 62.0
    assert report.max_total == 80.0
    assert report.percentage == 77.5
    assert report.meets_target is True          # 75-80 目标区间
    assert report.improvement_suggestions


def test_quality_assessor_computes_total_when_missing(config, fake_router,
                                                      sample_sections) -> None:
    fake_router.json_result = {
        "scores": [{"section": "A", "score": 10, "max": 15},
                   {"section": "B", "score": 8, "max": 10}],
    }
    report = QualityAssessor(config, fake_router, PromptBuilder()).assess(sample_sections)

    assert report.total_score == 18.0
    assert report.max_total == 25.0
    assert report.percentage == 72.0


def test_quality_assessor_empty_sections(config, fake_router) -> None:
    report = QualityAssessor(config, fake_router, PromptBuilder()).assess([])
    assert report.total_score == 0.0
    assert report.scores == []


def test_quality_assessor_llm_failure(config, sample_sections) -> None:
    class _Boom:
        def assess_quality(self, system_prompt, user_prompt):
            raise RuntimeError("LLM 不可用")

    report = QualityAssessor(config, _Boom(), PromptBuilder()).assess(sample_sections)
    assert report.total_score == 0.0
    assert report.raw == {}


def test_quality_target_range_constant() -> None:
    from src.checker.quality_assessor import TARGET_SCORE_RANGE

    assert TARGET_SCORE_RANGE == (75.0, 80.0)
