"""检查闭环批次接线测试（FR-019 / FR-020 / FR-024）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.analyzer.scoring_analyzer import ScoringAnalyzer, ScoringItem
from src.generator.prompt_builder import PromptBuilder
from src.models.document import ParsedDocument
from src.models.requirement import RequirementPoint


# --------------------------------------------------------------------------- #
# FR-019 原始解析产物留存与重放
# --------------------------------------------------------------------------- #
def test_step_parse_saves_raw_artifacts(config, tmp_db, tmp_path: Path) -> None:
    """解析时原始 content_list 必须落盘（可重放调参，实证 #18 的教训）。"""
    from src.pipeline import BidWritingPipeline

    pipeline = BidWritingPipeline(config=config, db_manager=tmp_db,
                                  ensure_knowledge_base=False)
    tender = tmp_path / "t.txt"
    tender.write_text("（测试）", encoding="utf-8")
    project_id = pipeline.step_parse(tender, parsed_raw={
        "content_list": [{"type": "text", "text": "项目名称：测试项目", "page_idx": 0}],
        "markdown": "", "images": {}, "metadata": {},
    })

    raw_path = pipeline._raw_parsed_path(project_id)
    assert raw_path.exists()
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    assert raw["content_list"][0]["text"] == "项目名称：测试项目"

    # 重放：改标准化规则后可复现对比（不写库）
    document = pipeline.replay_parse(project_id)
    assert document.total_blocks == 1
    assert document.project_info.get("project_name") == "测试项目"


def test_replay_without_artifacts_raises(config, tmp_db) -> None:
    from src.pipeline import BidWritingPipeline

    pipeline = BidWritingPipeline(config=config, db_manager=tmp_db,
                                  ensure_knowledge_base=False)
    with pytest.raises(FileNotFoundError, match="没有留存的原始解析产物"):
        pipeline.replay_parse("P-not-exists")


# --------------------------------------------------------------------------- #
# FR-020 评分分析三态
# --------------------------------------------------------------------------- #
class _StubScoringRouter:
    """返回注入的原始结果（模拟 LLM）。"""

    def __init__(self, raw: list) -> None:
        self.raw = raw

    def analyze_scoring(self, system_prompt, user_prompt) -> list:  # noqa: ANN001
        return self.raw


def _document(blocks: list[dict]) -> ParsedDocument:
    from src.parser.document_standardizer import DocumentStandardizer

    return DocumentStandardizer().standardize({"content_list": blocks}, "s.pdf")


def test_scoring_status_no_hit_when_no_keywords() -> None:
    """A 态：全文无评分关键词 → no_hit，且给出关键词命中统计（证明"确实没有"）。"""
    analyzer = ScoringAnalyzer(config := _config(), _StubScoringRouter([]), PromptBuilder())
    document = _document([{"type": "text", "text": "系统必须支持并发访问。", "page_idx": 0}])

    report = analyzer.analyze_with_status(document)

    assert report.status == "no_hit"
    assert report.scanned_blocks == 1
    assert report.hint_hits.get("评分", 0) == 0


def test_scoring_status_no_items_when_candidates_but_no_extract() -> None:
    """B 态：命中关键词但 LLM 没解析出结构化项 → no_items（建议人工确认）。"""
    analyzer = ScoringAnalyzer(_config(), _StubScoringRouter([]), PromptBuilder())
    document = _document([{"type": "text", "text": "评分标准：技术方案 0-15 分。", "page_idx": 0}])

    report = analyzer.analyze_with_status(document)

    assert report.status == "no_items"
    assert report.candidate_blocks >= 1


def test_scoring_status_ok() -> None:
    analyzer = ScoringAnalyzer(_config(), _StubScoringRouter(
        [{"section_name": "技术方案", "max_score": 15, "scoring_factors": ["完整性"]}]), 
        PromptBuilder())
    document = _document([{"type": "text", "text": "评分标准：技术方案 0-15 分。", "page_idx": 0}])

    report = analyzer.analyze_with_status(document)

    assert report.status == "ok"
    assert len(report.items) == 1
    assert isinstance(report.items[0], ScoringItem)


def _config():
    from src.config import get_config

    return get_config()


# --------------------------------------------------------------------------- #
# FR-024 阶段级门禁
# --------------------------------------------------------------------------- #
@pytest.fixture()
def pipeline(config, tmp_db):
    from src.pipeline import BidWritingPipeline

    return BidWritingPipeline(config=config, db_manager=tmp_db,
                              ensure_knowledge_base=False)


def test_generate_blocked_before_analysis(pipeline) -> None:
    """未做需求分析（无需求点）直接生成 → StageError，消息给出补做路径。"""
    from src.pipeline import StageError

    pid = pipeline.db.create_project("门禁项目", "gate.pdf")

    with pytest.raises(StageError, match="招标解析"):
        pipeline.step_generate(pid, ["DOC-06"])


def test_check_blocked_before_generation(pipeline) -> None:
    """无已生成正文直接检查 → StageError。"""
    from src.pipeline import StageError

    pid = pipeline.db.create_project("门禁项目2", "gate2.pdf")

    with pytest.raises(StageError, match="方案生成"):
        pipeline.step_check(pid)


def test_generate_allowed_after_requirements(pipeline) -> None:
    """有需求点（且无待复核）→ 门禁放行到 ReviewGate（不抛 StageError）。"""
    from src.pipeline import ReviewGateError

    pid = pipeline.db.create_project("门禁项目3", "gate3.pdf")
    pipeline.db.insert_requirements(pid, [RequirementPoint(
        req_id=f"{pid}-REQ-001", source_text="系统必须支持并发。",
        mandatory_level="MUST")])
    pipeline.review_requirement(f"{pid}-REQ-001", "MUST")

    # 通过阶段门禁后，被 ReviewGate 之外的错误（或正常完成）接管——不抛 StageError
    try:
        pipeline.step_generate(pid, ["DOC-01"])
    except StageError:
        pytest.fail("阶段门禁不应拦截已分析项目")
    except ReviewGateError:
        pytest.fail("已复核项目不应被 ReviewGate 拦截")


def test_scoring_status_accessor(pipeline) -> None:
    """未分析时返回 unknown 三态（前端不至于拿到 None）。"""
    pid = pipeline.db.create_project("S", "s.pdf")
    status = pipeline.scoring_status(pid)

    assert status["status"] == "unknown"
    assert "items_count" in status
