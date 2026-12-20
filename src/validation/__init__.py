"""配置校验（横切模块，不占 M01–M12 业务模块编号）。

为避免 ``python -m src.validation.config_validator`` 触发重复导入告警，
此处采用惰性导出：属性访问时才导入具体模块。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from src.validation.config_validator import ConfigValidator

__all__ = ["ConfigValidator", "PROMPT_TEMPLATE_NAMES"]


def __getattr__(name: str) -> Any:
    if name in ("ConfigValidator", "PROMPT_TEMPLATE_NAMES"):
        from src.validation import config_validator

        return getattr(config_validator, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
