"""Prompt 组装器（Jinja2）。

依据 docs/04 §3.3 / §4.7：
- 15 组模板，每组含 ``system.j2`` 与 ``user.j2``；
- 业务判定标准以**变量注入**方式传入（如 ``response_criteria``），
  不在模板中硬写，以便专家改配置即可生效（原则1）。
"""

from __future__ import annotations

from pathlib import Path

import jinja2
from loguru import logger

from src.config import PROJECT_ROOT

DEFAULT_TEMPLATE_DIR = PROJECT_ROOT / "config" / "prompts"

SYSTEM_TEMPLATE = "system.j2"
USER_TEMPLATE = "user.j2"


class PromptTemplateNotFound(Exception):
    """Prompt 模板不存在。"""


class PromptBuilder:
    """加载并渲染 Jinja2 Prompt 模板。"""

    def __init__(self, template_dir: str | Path | None = None) -> None:
        self.template_dir = Path(template_dir) if template_dir else DEFAULT_TEMPLATE_DIR
        self.env = jinja2.Environment(
            loader=jinja2.FileSystemLoader(str(self.template_dir)),
            undefined=jinja2.StrictUndefined,   # 变量缺失直接报错，避免静默产出错误 Prompt
            trim_blocks=True,
            lstrip_blocks=True,
            autoescape=False,
        )

    # ------------------------------------------------------------------ #
    def render(self, template_name: str, part: str = USER_TEMPLATE, **context) -> str:
        """渲染单个模板文件。

        Args:
            template_name: 模板目录名，如 ``requirement_extract``。
            part: ``system.j2`` 或 ``user.j2``。
            **context: 模板变量。
        """
        path = f"{template_name}/{part}"
        try:
            template = self.env.get_template(path)
        except jinja2.TemplateNotFound as exc:
            raise PromptTemplateNotFound(f"Prompt 模板不存在: {path}") from exc

        try:
            return template.render(**context)
        except jinja2.UndefinedError as exc:
            logger.error("Prompt 渲染缺少变量: {} -> {}", path, exc)
            raise

    def build(self, template_name: str, **context) -> tuple[str, str]:
        """渲染一组模板，返回 ``(system_prompt, user_prompt)``。"""
        system_prompt = self.render(template_name, SYSTEM_TEMPLATE, **context)
        user_prompt = self.render(template_name, USER_TEMPLATE, **context)
        return system_prompt, user_prompt

    def list_templates(self) -> list[str]:
        """列出可用的模板目录名。"""
        if not self.template_dir.exists():
            return []
        return sorted(
            child.name for child in self.template_dir.iterdir() if child.is_dir()
        )
