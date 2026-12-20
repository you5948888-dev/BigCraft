"""文档生成模块（模块 M03）。

为避免 ``analyzer → generator.prompt_builder`` 与
``generators → checker`` 之间形成循环导入，本包采用**惰性导出**：
仅在访问具体属性时才导入相应子模块。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from src.generator.document_factory import BatchResult, DocumentFactory, UnsupportedDocType
    from src.generator.generators import GenerationContext, get_generator_registry
    from src.generator.outline_generator import OutlineGenerator, OutlineNode
    from src.generator.prompt_builder import PromptBuilder, PromptTemplateNotFound
    from src.generator.section_writer import SectionWriter

_EXPORTS: dict[str, tuple[str, str]] = {
    "PromptBuilder": ("src.generator.prompt_builder", "PromptBuilder"),
    "PromptTemplateNotFound": ("src.generator.prompt_builder", "PromptTemplateNotFound"),
    "SectionWriter": ("src.generator.section_writer", "SectionWriter"),
    "OutlineGenerator": ("src.generator.outline_generator", "OutlineGenerator"),
    "OutlineNode": ("src.generator.outline_generator", "OutlineNode"),
    "DocumentFactory": ("src.generator.document_factory", "DocumentFactory"),
    "UnsupportedDocType": ("src.generator.document_factory", "UnsupportedDocType"),
    "BatchResult": ("src.generator.document_factory", "BatchResult"),
    "GenerationContext": ("src.generator.generators", "GenerationContext"),
    "GENERATOR_CLASSES": ("src.generator.generators", "GENERATOR_CLASSES"),
    "get_generator_registry": ("src.generator.generators", "get_generator_registry"),
    "get_registry_by_key": ("src.generator.generators", "get_registry_by_key"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(target[0])
    value = getattr(module, target[1])
    globals()[name] = value        # 缓存，后续访问直接命中
    return value
