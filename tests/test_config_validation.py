"""配置一致性校验器测试（横切模块）。

依据 docs/03 §5.2：校验项不通过必须拒绝启动。
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from src.config import PROJECT_ROOT, VALID_LEVELS
from src.models.requirement import RequirementPoint
from src.validation.config_validator import (
    PROMPT_SUFFIXES,
    PROMPT_TEMPLATE_NAMES,
    ConfigValidator,
)


# --------------------------------------------------------------------------- #
# 正常路径
# --------------------------------------------------------------------------- #
def test_validator_passes_on_real_config(config) -> None:
    """当前仓库配置应完全通过（5 项检查）。"""
    errors = ConfigValidator(config, project_root=PROJECT_ROOT).validate_all()
    assert errors == [], "配置校验未通过:\n" + "\n".join(errors)


def test_validate_or_raise_ok(config) -> None:
    ConfigValidator(config, project_root=PROJECT_ROOT).validate_or_raise()


def test_no_deferred_items_on_real_config(config) -> None:
    """Generator 注册表已就位，不应再有暂缓项。"""
    validator = ConfigValidator(config, project_root=PROJECT_ROOT)
    validator.validate_all()
    assert validator.deferred == []


# --------------------------------------------------------------------------- #
# 检查项 1：categories 与 DB 枚举一致
# --------------------------------------------------------------------------- #
def test_categories_consistent_with_db(config, tmp_db) -> None:
    pid = tmp_db.create_project("p", "a.pdf")
    tmp_db.insert_requirements(pid, [
        RequirementPoint(req_id=f"{pid}-REQ-001", source_text="a", category="功能需求"),
    ])
    errors = ConfigValidator(config, db_manager=tmp_db, project_root=PROJECT_ROOT).check_categories()
    assert errors == []


def test_categories_mismatch_detected(config, tmp_db) -> None:
    """DB 中出现配置未声明的 category → 报错。"""
    pid = tmp_db.create_project("p", "a.pdf")
    tmp_db.insert_requirements(pid, [
        RequirementPoint(req_id=f"{pid}-REQ-001", source_text="a", category="不存在的分类"),
    ])
    errors = ConfigValidator(config, db_manager=tmp_db, project_root=PROJECT_ROOT).check_categories()
    assert any("不存在的分类" in e for e in errors)


def test_categories_duplicate_detected(config) -> None:
    bad = replace(config, categories=["功能需求", "功能需求"])
    errors = ConfigValidator(bad, project_root=PROJECT_ROOT).check_categories()
    assert any("重复" in e for e in errors)


def test_categories_empty_detected(config) -> None:
    bad = replace(config, categories=[])
    errors = ConfigValidator(bad, project_root=PROJECT_ROOT).check_categories()
    assert any("不能为空" in e for e in errors)


# --------------------------------------------------------------------------- #
# 检查项 2：levels 合法
# --------------------------------------------------------------------------- #
def test_levels_valid(config) -> None:
    assert ConfigValidator(config, project_root=PROJECT_ROOT).check_levels() == []


def test_levels_missing_level_detected(config) -> None:
    rc = replace(config.requirement_classification,
                 levels={"MUST": ["必须"], "SHOULD": ["应"]})   # 缺 MAY
    bad = replace(config, requirement_classification=rc)
    errors = ConfigValidator(bad, project_root=PROJECT_ROOT).check_levels()
    assert any("缺少等级" in e for e in errors)


def test_levels_invalid_level_name_detected(config) -> None:
    rc = replace(config.requirement_classification,
                 levels={**config.requirement_classification.levels, "OTHER": ["x"]})
    bad = replace(config, requirement_classification=rc)
    errors = ConfigValidator(bad, project_root=PROJECT_ROOT).check_levels()
    assert any("非法等级" in e for e in errors)


def test_default_level_must_be_valid(config) -> None:
    rc = replace(config.requirement_classification, default_level="OTHER")
    bad = replace(config, requirement_classification=rc)
    errors = ConfigValidator(bad, project_root=PROJECT_ROOT).check_levels()
    assert any("default_level" in e for e in errors)


def test_levels_all_in_valid_enum(config) -> None:
    """配置中的等级键必须都在合法枚举内。"""
    assert set(config.requirement_classification.levels) <= set(VALID_LEVELS)


def test_empty_keyword_list_detected(config) -> None:
    rc = replace(config.requirement_classification,
                 levels={**config.requirement_classification.levels, "MAY": []})
    bad = replace(config, requirement_classification=rc)
    errors = ConfigValidator(bad, project_root=PROJECT_ROOT).check_levels()
    assert any("关键词列表为空" in e for e in errors)


# --------------------------------------------------------------------------- #
# 检查项 3：document_types ↔ Generator 注册表
# --------------------------------------------------------------------------- #
def test_document_types_ok(config) -> None:
    assert ConfigValidator(config, project_root=PROJECT_ROOT).check_document_types() == []


def test_document_types_count(config) -> None:
    """16 种投标文档 + 1 种系统输出。"""
    assert len(config.bid_document_types()) == 16
    assert len(config.document_types) == 17


def test_all_generators_registered(config) -> None:
    """document_types.yaml 声明的 Generator 必须全部实现。"""
    from src.generator import get_generator_registry

    registry = set(get_generator_registry())
    missing = [spec.generator for spec in config.document_types.values()
               if spec.generator not in registry]
    assert missing == []
    assert len(registry) == 16        # 16 个 Generator 类


def test_deviated_shared_generator(config) -> None:
    """DOC-03 与 DOC-10 共用 DeviationTableGenerator，用参数区分。"""
    business = config.doc_type_spec("DOC-03")
    technical = config.doc_type_spec("DOC-10")
    assert business.generator == technical.generator == "DeviationTableGenerator"
    assert business.generator_params["deviation_type"] == "business"
    assert technical.generator_params["deviation_type"] == "technical"


def test_source_categories_subset_of_categories(config) -> None:
    """偏离表的 source_categories 必须是已声明的分类。"""
    declared = set(config.categories)
    for spec in config.document_types.values():
        assert set(spec.source_categories) <= declared


# --------------------------------------------------------------------------- #
# 检查项 4：rule JSON schema
# --------------------------------------------------------------------------- #
def test_rule_json_ok(config) -> None:
    assert ConfigValidator(config, project_root=PROJECT_ROOT).check_rule_json() == []


def test_missing_rule_dir_detected(config, tmp_path: Path) -> None:
    errors = ConfigValidator(config, project_root=tmp_path).check_rule_json()
    assert len(errors) == 3        # 三个规则文件都缺失


def test_bad_rule_json_detected(config, tmp_path: Path) -> None:
    rule_dir = tmp_path / "knowledge_base" / "rule"
    rule_dir.mkdir(parents=True)
    (rule_dir / "compliance_rules.json").write_text("{ not json", encoding="utf-8")
    (rule_dir / "scoring_rules.json").write_text("[]", encoding="utf-8")
    (rule_dir / "taboo_words.json").write_text("{}", encoding="utf-8")

    errors = ConfigValidator(config, project_root=tmp_path).check_rule_json()
    assert any("解析失败" in e for e in errors)


def test_rule_missing_required_field_detected(config, tmp_path: Path) -> None:
    rule_dir = tmp_path / "knowledge_base" / "rule"
    rule_dir.mkdir(parents=True)
    (rule_dir / "compliance_rules.json").write_text(
        '[{"rule_id": "CR-1"}]', encoding="utf-8")          # 缺 name/severity/keywords
    (rule_dir / "scoring_rules.json").write_text("[]", encoding="utf-8")
    (rule_dir / "taboo_words.json").write_text(
        '{"competitor_names": []}', encoding="utf-8")       # 缺两个字段

    errors = ConfigValidator(config, project_root=tmp_path).check_rule_json()
    assert any("缺少字段" in e for e in errors)


def test_rule_invalid_severity_detected(config, tmp_path: Path) -> None:
    rule_dir = tmp_path / "knowledge_base" / "rule"
    rule_dir.mkdir(parents=True)
    (rule_dir / "compliance_rules.json").write_text(
        '[{"rule_id": "CR-1", "name": "n", "severity": "super", "keywords": ["k"]}]',
        encoding="utf-8")
    (rule_dir / "scoring_rules.json").write_text("[]", encoding="utf-8")
    (rule_dir / "taboo_words.json").write_text(
        '{"competitor_names": [], "negative_phrases": [], "forbidden_patterns": []}',
        encoding="utf-8")

    errors = ConfigValidator(config, project_root=tmp_path).check_rule_json()
    assert any("severity" in e for e in errors)


# --------------------------------------------------------------------------- #
# 检查项 5：Prompt 模板存在性
# --------------------------------------------------------------------------- #
def test_prompt_templates_ok(config) -> None:
    assert ConfigValidator(config, project_root=PROJECT_ROOT).check_prompt_templates() == []


def test_prompt_template_count(config) -> None:
    prompt_dir = PROJECT_ROOT / "config" / "prompts"
    found = [
        path for name in PROMPT_TEMPLATE_NAMES for suffix in PROMPT_SUFFIXES
        if (path := prompt_dir / name / suffix).exists()
    ]
    assert len(found) == 30
    assert len(PROMPT_TEMPLATE_NAMES) == 15


def test_missing_prompt_dir_detected(config, tmp_path: Path) -> None:
    errors = ConfigValidator(config, project_root=tmp_path).check_prompt_templates()
    assert any("目录不存在" in e for e in errors)


def test_missing_single_template_detected(config, tmp_path: Path) -> None:
    """缺少一个 system.j2 也应被报出。"""
    prompt_dir = tmp_path / "config" / "prompts"
    for name in PROMPT_TEMPLATE_NAMES:
        (prompt_dir / name).mkdir(parents=True, exist_ok=True)
        for suffix in PROMPT_SUFFIXES:
            (prompt_dir / name / suffix).write_text("x", encoding="utf-8")
    (prompt_dir / "section_write" / "system.j2").unlink()

    errors = ConfigValidator(config, project_root=tmp_path).check_prompt_templates()
    assert any("section_write/system.j2" in e for e in errors)


# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #
def test_validate_all_aggregates_multiple_errors(config, tmp_path: Path) -> None:
    """多个问题应一次性全部报出，而不是只报第一个。"""
    errors = ConfigValidator(config, project_root=tmp_path).validate_all()
    assert len(errors) >= 4


# --------------------------------------------------------------------------- #
# 模型端点配置：命名更名兼容 + 模型名覆盖 + VLM 段（2026-09-15）
# --------------------------------------------------------------------------- #
def test_llm_env_prefers_new_name(monkeypatch) -> None:
    """新名 LLM_API_KEY / LLM_API_BASE_URL 优先于旧名 DEEPSEEK_*。"""
    from src.config import AppConfig

    monkeypatch.setenv("LLM_API_KEY", "new-key")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "legacy-key")
    monkeypatch.setenv("LLM_API_BASE_URL", "http://new/v1")
    monkeypatch.setenv("DEEPSEEK_API_BASE_URL", "http://legacy/v1")

    cfg = AppConfig.load(env_path=Path("__no_such_env__"))
    assert cfg.llm.api_key == "new-key"
    assert cfg.llm.base_url == "http://new/v1"


def test_llm_env_legacy_name_still_supported(monkeypatch) -> None:
    """旧名 DEEPSEEK_* 仍兼容（既有部署不会被改名打破）。"""
    from src.config import AppConfig

    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_BASE_URL", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "legacy-key")
    monkeypatch.setenv("DEEPSEEK_API_BASE_URL", "http://legacy/v1")

    cfg = AppConfig.load(env_path=Path("__no_such_env__"))
    assert cfg.llm.api_key == "legacy-key"
    assert cfg.llm.base_url == "http://legacy/v1"


def test_llm_model_env_overrides_yaml(monkeypatch) -> None:
    """LLM_MODEL 覆盖 yaml 中的 model_name（服务端换模型只改 .env 一行）。"""
    from src.config import AppConfig

    monkeypatch.setenv("LLM_MODEL", "Served-Model-New")
    cfg = AppConfig.load(env_path=Path("__no_such_env__"))
    assert {m.model_name for m in cfg.llm.models.values()} == {"Served-Model-New"}


def test_vlm_section_loaded_from_env(monkeypatch) -> None:
    """VLM 段（新增）：模型名与端点来自 .env；未启用时 ready=False。"""
    from src.config import AppConfig

    monkeypatch.setenv("VLM_API_BASE_URL", "http://vlm/v1")
    monkeypatch.setenv("VLM_API_KEY", "vlm-key")
    monkeypatch.delenv("VLM_MODEL", raising=False)

    cfg = AppConfig.load(env_path=Path("__no_such_env__"))
    assert cfg.vlm.model_name                  # yaml 里有默认值
    assert cfg.vlm.api_base == "http://vlm/v1"
    assert cfg.vlm.api_key == "vlm-key"
    assert cfg.vlm.enabled is False            # 默认不启用
    assert cfg.vlm.ready is False              # 未启用 → 不具备调用条件


def test_vlm_model_env_overrides(monkeypatch) -> None:
    from src.config import AppConfig

    monkeypatch.setenv("VLM_MODEL", "Another-VL")
    cfg = AppConfig.load(env_path=Path("__no_such_env__"))
    assert cfg.vlm.model_name == "Another-VL"
