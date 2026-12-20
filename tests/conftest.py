"""pytest 公共夹具。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

# 保证可以 import src（无论从何处运行 pytest）
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import AppConfig, get_config  # noqa: E402
from src.database.db_manager import DatabaseManager  # noqa: E402
from src.models.document import DocumentBlock, ParsedDocument  # noqa: E402
from src.models.requirement import RequirementPoint  # noqa: E402

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


# --------------------------------------------------------------------------- #
# 假 LLM 路由器（测试不发起任何网络请求）
# --------------------------------------------------------------------------- #
class FakeLLMRouter:
    """可配置的 LLM 路由器替身。"""

    def __init__(self, text: str = "## 章节一\n这是测试生成的章节内容，用于验证流程。",
                 json_result: Any = None) -> None:
        self.text = text
        self.json_result = json_result
        self.calls: list[tuple[str, str]] = []

    # 与 LLMRouter 保持一致的接口 --------------------------------------- #
    def call(self, task_type: str, system_prompt: str, user_prompt: str, tier=None) -> str:
        self.calls.append((task_type, user_prompt))
        return self.text

    def call_json(self, task_type: str, system_prompt: str, user_prompt: str, tier=None) -> Any:
        self.calls.append((task_type, user_prompt))
        return self.json_result

    def tier_of(self, task_type: str) -> str:
        return "fast"

    def extract_requirements(self, system_prompt: str, user_prompt: str) -> list:
        self.calls.append(("requirement_extraction", user_prompt))
        return self.json_result if isinstance(self.json_result, list) else []

    def analyze_scoring(self, system_prompt: str, user_prompt: str) -> list:
        self.calls.append(("scoring_analysis", user_prompt))
        return self.json_result if isinstance(self.json_result, list) else []

    def detect_risks(self, system_prompt: str, user_prompt: str) -> list:
        self.calls.append(("risk_detection", user_prompt))
        return self.json_result if isinstance(self.json_result, list) else []

    def generate_outline(self, system_prompt: str, user_prompt: str) -> dict:
        return self.json_result if isinstance(self.json_result, dict) else {}

    def write_section(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append(("section_writing", user_prompt))
        return self.text

    def generate_deviation(self, system_prompt: str, user_prompt: str) -> dict:
        self.calls.append(("deviation_generation", user_prompt))
        return self.json_result if isinstance(self.json_result, dict) else {
            "偏离状态": "无偏离", "投标响应": "我方完全满足该要求。", "说明": ""
        }

    def generate_plan(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append(("plan_generation", user_prompt))
        return self.text

    def check_compliance(self, system_prompt: str, user_prompt: str) -> dict:
        self.calls.append(("compliance_check", user_prompt))
        return self.json_result if isinstance(self.json_result, dict) else {}

    def assess_quality(self, system_prompt: str, user_prompt: str) -> dict:
        self.calls.append(("quality_assessment", user_prompt))
        return self.json_result if isinstance(self.json_result, dict) else {}


@pytest.fixture()
def fake_router() -> FakeLLMRouter:
    return FakeLLMRouter()


# --------------------------------------------------------------------------- #
# 配置与数据库
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session")
def config() -> AppConfig:
    """全局配置（会话级）。"""
    return get_config(reload=True)


@pytest.fixture(scope="session", autouse=True)
def _isolate_output_dir(tmp_path_factory) -> "Any":
    """把**产物输出目录**指向临时目录（FR-059 配套的测试卫生）。

    背景（2026-09-17 实测）：测试用临时库建项目，但产物仍写进真实
    ``data/output/<测试项目ID>`` ——跑几次测试就攒下十几个"孤立产物目录"
    （项目不在库里、目录还在），页 5 的磁盘自检每次都能查出它们。
    根因是输出目录被各模块以模块级常量引用，这里统一改指向临时目录。
    """
    monkeypatch = pytest.MonkeyPatch()
    target = tmp_path_factory.mktemp("output")
    import src.generator.generators.base as base_module
    import src.output.bid_assembler as assembler_module
    import src.pipeline as pipeline_module

    for module in (pipeline_module, base_module, assembler_module):
        if hasattr(module, "DEFAULT_OUTPUT_DIR"):
            monkeypatch.setattr(module, "DEFAULT_OUTPUT_DIR", target)
    yield
    monkeypatch.undo()


@pytest.fixture()
def tmp_db(tmp_path: Path, config: AppConfig) -> DatabaseManager:
    """临时 SQLite 数据库（已建表）。"""
    db = DatabaseManager(tmp_path / "test.db")
    db.init_db()
    yield db
    db.close()


# --------------------------------------------------------------------------- #
# 样例数据
# --------------------------------------------------------------------------- #
@pytest.fixture()
def sample_mineru_output() -> dict:
    """模拟 MinerU 返回结构。"""
    return {
        "content_list": [
            {"type": "text", "text": "项目名称：智慧城市数据中台建设项目", "page_idx": 0},
            {"type": "text", "text": "招标编号：SZ-2026-001", "page_idx": 0},
            {"type": "title", "text": "第一章 投标须知", "page_idx": 1},
            {"type": "text", "text": "投标文件必须在2026年10月1日9:00前递交。", "page_idx": 1},
            {"type": "title", "text": "第二章 技术要求", "page_idx": 2},
            {"type": "text", "text": "系统必须支持不少于1000个并发用户访问。", "page_idx": 2},
            {"type": "text", "text": "系统应支持多租户管理。", "page_idx": 2},
            {"type": "text", "text": "系统响应时间不得超过3秒。", "page_idx": 3},
            {"type": "title", "text": "2.1 性能要求", "page_idx": 3},
            {"type": "text", "text": "系统架构采用分层设计。", "page_idx": 3},
            {"type": "table", "table_body": "<table><tr><td>指标</td><td>要求</td></tr></table>",
             "page_idx": 4},
        ],
        "markdown": "",
        "images": {},
        "metadata": {},
    }


@pytest.fixture()
def sample_document(sample_mineru_output) -> ParsedDocument:
    """标准化后的解析文档。"""
    from src.parser.document_standardizer import DocumentStandardizer

    return DocumentStandardizer().standardize(sample_mineru_output, "sample_tender.pdf",
                                              doc_id="P0001")


@pytest.fixture()
def sample_requirements() -> list[RequirementPoint]:
    """一组已分类的需求点。"""
    from src.analyzer.requirement_classifier import RequirementClassifier
    from src.models.requirement import RequirementAnalysis

    config = get_config()
    points = [
        RequirementPoint(req_id="P0001-REQ-001",
                         source_text="系统必须支持不少于1000个并发用户访问。",
                         description="支持1000并发", category="性能需求", mandatory_level=""),
        RequirementPoint(req_id="P0001-REQ-002",
                         source_text="系统应支持多租户管理。",
                         description="多租户", category="功能需求", mandatory_level=""),
        RequirementPoint(req_id="P0001-REQ-003",
                         source_text="系统响应时间不得超过3秒。",
                         description="响应时间3秒", category="性能需求", mandatory_level=""),
        RequirementPoint(req_id="P0001-REQ-004",
                         source_text="系统架构采用分层设计。",
                         description="分层架构", category="功能需求", mandatory_level=""),
    ]
    RequirementClassifier(config).classify(points)
    return RequirementAnalysis(doc_id="P0001", project_id="P0001",
                               requirements=points).requirements


# --------------------------------------------------------------------------- #
# 分级回归测试集
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session")
def classification_cases() -> list[dict[str, Any]]:
    with (FIXTURES_DIR / "classification_cases.yaml").open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data.get("cases") or []


@pytest.fixture(scope="session")
def classification_schema() -> dict[str, Any]:
    with (FIXTURES_DIR / "classification_cases.yaml").open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data.get("schema") or {}


@pytest.fixture()
def sample_sections():
    """样例投标章节。"""
    from src.models.proposal import BidSection

    return [
        BidSection(section_id="S001", title="总体设计方案", level=1,
                   content="本方案采用分层架构设计，系统支持多租户管理，"
                           "并发能力达到2000，响应时间控制在1秒以内。"),
        BidSection(section_id="S002", title="详细设计方案", level=1,
                   content="针对系统响应时间不得超过3秒的要求，我方方案如下："
                           "采用Redis Cluster缓存，实测平均响应时间150ms。"),
    ]


def dump_json(payload: Any) -> str:
    """调试用 JSON 序列化。"""
    return json.dumps(payload, ensure_ascii=False, default=str)
