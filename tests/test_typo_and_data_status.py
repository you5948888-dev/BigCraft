"""错别字检查（FR-061 / C26）与知识库数据状态（C24/FR-031 可执行部分）。

两件事都属于"**把已经知道的问题说在明处**"：

1. **错别字与用字规范**：词表驱动（专家可扩）+ 3 项字符级规则，零 LLM；
   关键设计是 `context` 限定（"登陆地点"是正确用法，只有"登陆系统"才算错写）——
   用例专门守住"不误报同形正确用法"。
2. **知识库数据状态**：企业/项目库当前是仓库自带示例数据（`_example: true`），
   页面与 CLI 必须显式提示"**当前没有真实内容**"（D35 口径的可执行落点）。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.checker.typo_checker import TypoChecker
from src.knowledge.data_status import scan_knowledge_data
from src.models.proposal import BidSection


def _sections(*contents: str) -> list[BidSection]:
    return [BidSection(section_id=f"S{index:03d}", title=f"章节{index}", level=1,
                       content=content)
            for index, content in enumerate(contents, start=1)]


# --------------------------------------------------------------------------- #
# FR-061：错别字与用字规范（零 LLM，词表驱动）
# --------------------------------------------------------------------------- #
def test_typo_word_hit_reports_with_evidence_and_location(config) -> None:
    """词表命中要给出"错在哪、应该是啥、在哪个章节第几段、上下文"——可回溯才可改。"""
    report = TypoChecker(config).check(_sections("我方负责制做系统集成方案。"))

    assert report.total == 1
    finding = report.findings[0]
    assert "制做" in finding.message and "制作" in finding.message
    assert finding.section_title == "章节1" and finding.paragraph == 1
    assert "制做" in finding.evidence


def test_typo_context_guard_avoids_false_positive(config) -> None:
    """`context` 限定：同形正确用法不得误报（"登陆地点"正确，"登陆系统"才是错写）。"""
    report = TypoChecker(config).check(_sections(
        "我方人员将从指定登陆地点进入现场。",     # 正确用法 → 不报
        "用户使用账号登陆系统后即可查询。",       # 应为"登录" → 报
    ))

    assert report.total == 1
    assert report.findings[0].section_title == "章节2"


def test_typo_exclude_context_prevents_false_positive(config) -> None:
    """`exclude_context`：正确用法不得误报——"投标文件递交截止时间…2026年9月28日"是对的。

    背景：真实成稿复核时命中一处"截止"，人工确认是**误报**（"截止时间"为规范用法），
    因此词表新增 `exclude_context` 反例守卫，并用本用例锁死。
    """
    report = TypoChecker(config).check(_sections(
        "我方已充分知悉并承诺严格遵守投标文件递交截止时间，投标文件将于2026年9月28日提交。",
        "报名截止2026年9月20日，逾期不再受理。",       # 应为"截至" → 报
    ))

    assert report.total == 1
    assert "截止2026年9月20日" in report.findings[0].evidence


def test_typo_character_rules_detect_punctuation_issues(config) -> None:
    """字符级规则：重复标点、标点前空格、中文后半角标点（均属提示级）。"""
    report = TypoChecker(config).check(_sections("我方承诺如下：。。 具体见附件 ，详见第二章,"))
    kinds = {finding.kind for finding in report.findings}

    assert "repeated_punctuation" in kinds
    assert "space_before_punctuation" in kinds
    assert "halfwidth_punctuation_after_chinese" in kinds
    assert all(f.severity == "minor" for f in report.findings)


def test_typo_report_states_its_own_limits(config) -> None:
    """报告必须写明"词表驱动、不承诺查全"——避免被当成语法纠错。"""
    report = TypoChecker(config).check(_sections("本方案完全满足要求。"))

    payload = report.to_dict()
    assert payload["total"] == 0
    assert payload["dict_entries"] > 0
    assert "不承诺查全" in payload["scope_note"]


def test_typo_checker_degrades_honestly_without_word_file(tmp_path: Path) -> None:
    """词表缺失/非法时如实降级为空表（记录日志），不抛异常、不假装通过。"""
    missing = tmp_path / "nope.json"
    report = TypoChecker(None, word_file=missing).check(_sections("制做"))

    assert report.total == 0 and report.dict_entries == 0

    broken = tmp_path / "broken.json"
    broken.write_text("{ not json", encoding="utf-8")
    assert TypoChecker(None, word_file=broken).check(_sections("制做")).total == 0


def test_pipeline_typo_report_covers_all_generated_docs(tmp_db, config) -> None:
    """`doc_type=None` 时检查**全部已生成文档**（一册标书里任何一处错字都算）。"""
    from src.pipeline import BidWritingPipeline

    pipeline = BidWritingPipeline(config=config, db_manager=tmp_db,
                                 ensure_knowledge_base=False)
    project = pipeline.db.create_project("错别字检查项目", "typo.pdf")
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections("我方负责按装设备。"))
    pipeline.db.insert_bid_sections(project, "DOC-07", 1, _sections("详见下表,并附说明。"))

    payload = pipeline.typo_report(project, doc_type=None)

    assert payload["total"] >= 2
    assert payload["doc_type"] == "（全部已生成文档）"


# --------------------------------------------------------------------------- #
# C24/FR-031：知识库数据状态（"当前没有真实内容"必须可见）
# --------------------------------------------------------------------------- #
def _write_kb(root: Path, base: str, name: str, payload: dict) -> None:
    directory = root / base
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(json.dumps(payload, ensure_ascii=False),
                                  encoding="utf-8")


def test_scan_flags_placeholder_knowledge_base(tmp_path: Path) -> None:
    """企业/项目/素材/行业库全为示例 → `is_placeholder=True` 且给出可展示结论。"""
    for base in ("company", "project", "material", "industry"):
        _write_kb(tmp_path, base, "data.json",
                  {"items": [{"name": "示例", "_example": True}]})
    _write_kb(tmp_path, "rule", "compliance_rules.json", {"rules": [{"id": "CR-001"}]})

    status = scan_knowledge_data(tmp_path)

    assert status["is_placeholder"] is True
    assert "没有真实内容" in status["headline"]
    assert "company" in status["content_critical_placeholder"]
    by_name = {item["name"]: item for item in status["bases"]}
    assert by_name["company"]["status"] == "placeholder"
    assert by_name["rule"]["status"] == "real"


def test_scan_reports_real_content_when_no_example_markers(tmp_path: Path) -> None:
    """导入真实资料（去掉 `_example` 标记）后，状态必须变为"已包含非示例资料"。"""
    _write_kb(tmp_path, "company", "qualifications.json",
              {"items": [{"name": "某某科技有限公司", "level": "一级"}]})

    status = scan_knowledge_data(tmp_path)

    assert status["is_placeholder"] is False
    assert status["has_real_content"] is True


def test_repo_knowledge_base_is_currently_placeholder() -> None:
    """**现状锁定**：仓库自带知识库当前仍为示例数据（D35 口径的事实依据）。

    真实资料导入后本用例会失败——那时应同步更新《11》《12》《17》的结论口径，
    这正是我们要被提醒的时机（不是把断言删掉）。
    """
    status = scan_knowledge_data()

    assert status["is_placeholder"] is True
    assert status["placeholder_bases"]


def test_pipeline_exposes_knowledge_status(tmp_db, config) -> None:
    """页面侧边栏与 CLI 都走同一个入口（口径唯一来源）。"""
    from src.pipeline import BidWritingPipeline

    pipeline = BidWritingPipeline(config=config, db_manager=tmp_db,
                                 ensure_knowledge_base=False)
    status = pipeline.knowledge_data_status()

    assert "is_placeholder" in status and "bases" in status


@pytest.mark.parametrize("base", ["company", "project"])
def test_empty_base_is_counted(tmp_path: Path, base: str) -> None:
    """空库（目录不存在或无 JSON）也要出现在状态表里——"没有数据"必须可见。"""
    status = scan_knowledge_data(tmp_path)
    by_name = {item["name"]: item for item in status["bases"]}

    assert by_name[base]["files"] == 0
    assert by_name[base]["status"] == "empty"
