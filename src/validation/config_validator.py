"""配置一致性校验器（横切模块）。

启动时运行；任一项不通过则拒绝启动。校验项（依据 docs/03 §5.2）：

1. ``categories`` 与 SQLite ``requirements.category`` 枚举一致；
2. ``requirement_classification.levels`` 非空且取值合法；
3. ``document_types.yaml`` 的 ``doc_type`` 与 Generator 注册表匹配；
4. ``knowledge_base/rule/*.json`` 符合 Schema；
5. 15 组 × 2 = 30 个 ``.j2`` 模板文件全部存在。

用法::

    python -m src.validation.config_validator
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT, VALID_LEVELS, AppConfig, get_config

#: 15 组 Prompt 模板目录名（依据 docs/04 §3.3）
PROMPT_TEMPLATE_NAMES: tuple[str, ...] = (
    "requirement_extract",
    "section_write",
    "compliance_check",
    "deviation_table",
    "implementation_plan",
    "training_plan",
    "after_sales",
    "scoring_analysis",
    "company_intro",
    "project_cases",
    "personnel_intro",
    "demo_plan",
    "innovation_plan",
    "simulated_evaluation",
    "bid_strategy",
)

PROMPT_SUFFIXES: tuple[str, ...] = ("system.j2", "user.j2")

#: 规则文件 Schema 定义
RULE_SCHEMAS: dict[str, dict[str, Any]] = {
    "compliance_rules.json": {
        "root": "list",
        "required": ("rule_id", "name", "severity", "keywords"),
        "enums": {"severity": ("critical", "major", "minor")},
    },
    "scoring_rules.json": {
        "root": "list",
        "required": ("rule_id", "name", "typical_max_score"),
        "enums": {},
    },
    "taboo_words.json": {
        "root": "dict",
        "required": ("competitor_names", "negative_phrases", "forbidden_patterns"),
        "enums": {},
    },
}


class ConfigValidator:
    """配置一致性校验器。"""

    def __init__(self, config: AppConfig, db_manager: Any | None = None,
                 project_root: Path | None = None) -> None:
        self.config = config
        self.db = db_manager
        self.root = Path(project_root) if project_root else PROJECT_ROOT
        #: 因后续批次尚未落地而暂缓的检查项（不计入错误）
        self.deferred: list[str] = []

    # ------------------------------------------------------------------ #
    def validate_all(self) -> list[str]:
        """执行全部校验，返回**错误**描述列表（空列表表示全部通过）。

        依赖后续批次产物的检查项会记录到 :attr:`deferred`，不计入错误，
        以免批次未完成时阻塞启动。
        """
        self.deferred = []
        errors: list[str] = []
        errors += self.check_categories()
        errors += self.check_levels()
        errors += self.check_document_types()
        errors += self.check_rule_json()
        errors += self.check_prompt_templates()
        return errors

    def validate_or_raise(self) -> None:
        """校验不通过则抛出 RuntimeError（启动阶段调用）。"""
        errors = self.validate_all()
        if errors:
            detail = "\n".join(f"  - {e}" for e in errors)
            raise RuntimeError(f"配置一致性校验未通过（共 {len(errors)} 项）:\n{detail}")

    # -- 1. categories --------------------------------------------------- #
    def check_categories(self) -> list[str]:
        errors: list[str] = []
        categories = set(self.config.categories)
        if len(categories) != len(self.config.categories):
            errors.append("categories 存在重复项")
        if not categories:
            errors.append("categories 不能为空")

        if self.db is not None:
            for used in self.db.distinct_categories():
                if used not in categories:
                    errors.append(
                        f"数据库 requirements.category 出现未在 config.yaml 声明的取值: {used!r}"
                    )
        return errors

    # -- 2. levels ------------------------------------------------------- #
    def check_levels(self) -> list[str]:
        errors: list[str] = []
        rc = self.config.requirement_classification

        missing = [lv for lv in VALID_LEVELS if lv not in rc.levels]
        if missing:
            errors.append(f"requirement_classification.levels 缺少等级: {missing}")

        extra = [lv for lv in rc.levels if lv not in VALID_LEVELS]
        if extra:
            errors.append(f"requirement_classification.levels 含非法等级: {extra}")

        for level, keywords in rc.levels.items():
            if not keywords:
                errors.append(f"levels.{level} 关键词列表为空")
            if len(set(keywords)) != len(keywords):
                errors.append(f"levels.{level} 存在重复关键词")

        if rc.default_level not in VALID_LEVELS:
            errors.append(f"default_level 非法: {rc.default_level!r}")

        if not rc.interceptors:
            errors.append("requirement_classification.interceptors 不能为空")

        if rc.rule_level_priority not in ("highest", "lowest"):
            errors.append(f"rule_level_priority 非法: {rc.rule_level_priority!r}")

        if rc.llm_rule_conflict_policy not in ("highest", "lowest", "rule"):
            errors.append(f"llm_rule_conflict_policy 非法: {rc.llm_rule_conflict_policy!r}")
        return errors

    # -- 3. document_types ----------------------------------------------- #
    def check_document_types(self) -> list[str]:
        errors: list[str] = []
        specs = self.config.document_types

        # 3.1 数量：16 种投标文档 + 1 种系统输出
        bid_specs = [s for s in specs.values() if not s.is_system_output]
        sys_specs = [s for s in specs.values() if s.is_system_output]
        if len(bid_specs) != 16:
            errors.append(f"投标文档类型应为 16 种，实际 {len(bid_specs)} 种")
        if len(sys_specs) != 1:
            errors.append(f"系统输出文档应为 1 种，实际 {len(sys_specs)} 种")

        # 3.2 key 唯一
        keys = [s.key for s in specs.values()]
        if len(set(keys)) != len(keys):
            errors.append("document_types 存在重复的 key")

        # 3.3 必填项
        for doc_id, spec in specs.items():
            if not spec.generator:
                errors.append(f"document_types.{doc_id} 缺少 generator")
            if spec.output_format not in ("docx", "xlsx"):
                errors.append(f"document_types.{doc_id} output_format 非法: {spec.output_format!r}")
            for cat in spec.source_categories:
                if cat not in set(self.config.categories):
                    errors.append(
                        f"document_types.{doc_id} source_categories 含未声明分类: {cat!r}"
                    )

        # 3.4 与 Generator 注册表匹配（批次 4 落地；此处尝试导入）
        try:  # pragma: no cover - 注册表在后续批次提供
            from src.generator import get_generator_registry  # type: ignore

            registry = set(get_generator_registry().keys())
            for doc_id, spec in specs.items():
                if spec.generator not in registry:
                    errors.append(
                        f"document_types.{doc_id} 的 generator={spec.generator!r} 未在注册表中"
                    )
        except ImportError:
            self.deferred.append(
                "[待批次4] Generator 注册表尚未提供，暂缓 doc_type 与 Generator 的匹配校验"
            )
        return errors

    # -- 4. rule JSON ---------------------------------------------------- #
    def check_rule_json(self) -> list[str]:
        errors: list[str] = []
        rule_dir = self.root / "knowledge_base" / "rule"

        for filename, schema in RULE_SCHEMAS.items():
            path = rule_dir / filename
            if not path.exists():
                errors.append(f"规则文件缺失: {path.relative_to(self.root)}")
                continue
            try:
                with path.open("r", encoding="utf-8") as fh:
                    data = json.load(fh)
            except json.JSONDecodeError as exc:
                errors.append(f"规则文件 JSON 解析失败: {filename} ({exc})")
                continue

            is_list = isinstance(data, list)
            if schema["root"] == "list" and not is_list:
                errors.append(f"{filename} 根节点应为数组")
                continue
            if schema["root"] == "dict" and is_list:
                errors.append(f"{filename} 根节点应为对象")
                continue

            items = data if is_list else [data]
            for idx, item in enumerate(items):
                if not isinstance(item, dict):
                    errors.append(f"{filename}[{idx}] 应为对象")
                    continue
                for field in schema["required"]:
                    if field not in item:
                        errors.append(f"{filename}[{idx}] 缺少字段: {field}")
                for field, allowed in schema["enums"].items():
                    value = item.get(field)
                    if value is not None and value not in allowed:
                        errors.append(f"{filename}[{idx}].{field} 取值非法: {value!r}")
        return errors

    # -- 5. Prompt 模板 -------------------------------------------------- #
    def check_prompt_templates(self) -> list[str]:
        errors: list[str] = []
        prompt_dir = self.root / "config" / "prompts"

        if not prompt_dir.exists():
            errors.append(f"Prompt 模板目录不存在: {prompt_dir.relative_to(self.root)}")
            return errors

        for name in PROMPT_TEMPLATE_NAMES:
            for suffix in PROMPT_SUFFIXES:
                path = prompt_dir / name / suffix
                if not path.exists():
                    errors.append(f"Prompt 模板缺失: config/prompts/{name}/{suffix}")

        expected = len(PROMPT_TEMPLATE_NAMES) * len(PROMPT_SUFFIXES)
        if errors:
            errors.append(f"Prompt 模板应为 {expected} 个文件")
        return errors


# --------------------------------------------------------------------------- #
# 命令行入口
# --------------------------------------------------------------------------- #
def main() -> int:
    """独立运行校验器：python -m src.validation.config_validator"""
    # 中文环境下控制台默认 GBK，统一为 UTF-8 避免字符编码异常
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):  # pragma: no cover
            pass

    from src.database.db_manager import DatabaseManager

    config = get_config()
    db = DatabaseManager(config.database.path)
    db.init_db()

    validator = ConfigValidator(config, db_manager=db)
    errors = validator.validate_all()

    for item in validator.deferred:
        print(f"[DEFER] {item}")

    if errors:
        print(f"[FAIL] 配置一致性校验未通过（{len(errors)} 项）:")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("[OK] 配置一致性校验全部通过")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
