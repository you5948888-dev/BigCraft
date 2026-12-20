"""大纲生成器（模块 M03）。

依据 docs/04 §3.3：优先使用模板库中的默认大纲
（``knowledge_base/template/outlines/default_outline.json``），
可选通过 LLM 结合招标要求做结构微调。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

from src.config import PROJECT_ROOT, AppConfig
from src.generator.prompt_builder import PromptBuilder
from src.models.requirement import RequirementPoint

DEFAULT_OUTLINE_PATH = PROJECT_ROOT / "knowledge_base" / "template" / "outlines" / "default_outline.json"

#: 核心响应区章节的标题特征
CORE_SECTION_HINTS = ("详细设计", "技术方案", "核心")


@dataclass
class OutlineNode:
    """大纲节点。"""

    node_id: str
    title: str
    level: int = 1
    children: list["OutlineNode"] = field(default_factory=list)

    def walk(self) -> list["OutlineNode"]:
        """深度优先展开（含自身）。"""
        nodes = [self]
        for child in self.children:
            nodes.extend(child.walk())
        return nodes

    @property
    def is_core(self) -> bool:
        return any(hint in self.title for hint in CORE_SECTION_HINTS)


# --------------------------------------------------------------------------- #
# 大纲 ↔ 扁平条目互转（FR-050：前端用"层级 + 标题"的扁平表编辑大纲）
#
# 存储与编辑采用**扁平有序表**（`[{"title": ..., "level": ...}]`）而不是嵌套树：
# 表格里增删行、调层级最直观；层级由 level 表达，树在生成前重建。
# --------------------------------------------------------------------------- #
def nodes_to_items(nodes: list[OutlineNode]) -> list[dict]:
    """大纲树 → 扁平条目（先序，保证与文档顺序一致）。"""
    items: list[dict] = []
    for root in nodes:
        for node in root.walk():
            items.append({"title": node.title, "level": node.level})
    return items


def items_to_nodes(items: list[dict]) -> list[OutlineNode]:
    """扁平条目 → 大纲树。

    - 空标题的行**直接跳过**（前端允许留空行，不静默产生"未命名章节"）；
    - 层级夹在 1~3；层级跳变（如 1 → 3）按最近的上层节点挂载，不报错；
    - ``node_id`` 用序号生成并保证唯一（它是下游章节 ID 的来源）。
    """
    roots: list[OutlineNode] = []
    stack: list[OutlineNode] = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        if not title:
            continue
        try:
            level = int(item.get("level") or 1)
        except (TypeError, ValueError):
            level = 1
        level = min(max(level, 1), 3)
        node = OutlineNode(node_id=f"N{index:03d}", title=title, level=level)
        while stack and stack[-1].level >= level:
            stack.pop()
        if stack:
            stack[-1].children.append(node)
        else:
            roots.append(node)
        stack.append(node)
    return roots


class OutlineGenerator:
    """投标文档大纲生成器。"""

    def __init__(self, config: AppConfig, llm_router=None,
                 prompt_builder: PromptBuilder | None = None,
                 outline_path: str | Path | None = None) -> None:
        self.config = config
        self.llm = llm_router
        self.prompts = prompt_builder or PromptBuilder()
        self.outline_path = Path(outline_path) if outline_path else DEFAULT_OUTLINE_PATH

    # ------------------------------------------------------------------ #
    def generate(self, requirements: list[RequirementPoint], doc_type: str = "tech_proposal") -> list[OutlineNode]:
        """生成大纲；模板缺失时退回内置默认结构。"""
        raw = self._load_template()

        # 仅当存在专用 outline_generation 模板时才做 LLM 微调
        # （15 组模板中当前无该模板，故默认直接沿用模板大纲）
        if self.llm is not None and requirements and "outline_generation" in self.prompts.list_templates():
            refined = self._refine_with_llm(raw, requirements)
            if refined:
                raw = refined

        nodes = [self._to_node(item) for item in raw]
        if not nodes:
            logger.warning("大纲为空，使用内置默认结构")
            nodes = [self._to_node(item) for item in self._builtin_outline()]
        return nodes

    # ------------------------------------------------------------------ #
    def _load_template(self) -> list[dict]:
        if not self.outline_path.exists():
            logger.warning("大纲模板不存在，使用内置默认结构: {}", self.outline_path)
            return self._builtin_outline()
        try:
            with self.outline_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("大纲模板加载失败: {}", exc)
            return self._builtin_outline()
        sections = data.get("sections") if isinstance(data, dict) else data
        return sections if isinstance(sections, list) else self._builtin_outline()

    def _refine_with_llm(self, raw: list[dict], requirements: list[RequirementPoint]) -> list[dict] | None:
        """可选：让 LLM 依据招标要求微调大纲结构。"""
        try:
            system_prompt, user_prompt = self.prompts.build(
                "outline_generation",
                requirements=[
                    {"req_id": r.req_id, "description": r.description,
                     "mandatory_level": r.mandatory_level}
                    for r in requirements
                ],
                base_outline=json.dumps(raw, ensure_ascii=False),
            )
            result = self.llm.generate_outline(system_prompt, user_prompt)
        except Exception as exc:  # noqa: BLE001 - 微调失败不影响主流程
            logger.warning("大纲 LLM 微调失败，沿用模板: {}", exc)
            return None
        sections = result.get("sections") if isinstance(result, dict) else None
        return sections if isinstance(sections, list) and sections else None

    # ------------------------------------------------------------------ #
    @staticmethod
    def _to_node(item: dict, prefix: str = "") -> OutlineNode:
        node_id = f"{prefix}{item.get('id', '')}".strip() or "1"
        node = OutlineNode(
            node_id=node_id,
            title=str(item.get("title") or "未命名章节"),
            level=int(item.get("level") or 1),
        )
        for child in (item.get("children") or []):
            if isinstance(child, dict):
                node.children.append(OutlineGenerator._to_node(child, prefix=f"{node_id}."))
        return node

    @staticmethod
    def _builtin_outline() -> list[dict]:
        """内置默认大纲（依据讨论第一轮·李工的技术方案典型结构）。"""
        return [
            {"id": "1", "title": "项目理解与需求分析", "level": 1, "children": [
                {"id": "1.1", "title": "项目背景理解", "level": 2},
                {"id": "1.2", "title": "建设目标理解", "level": 2},
                {"id": "1.3", "title": "重点难点分析", "level": 2},
            ]},
            {"id": "2", "title": "总体设计方案", "level": 1, "children": [
                {"id": "2.1", "title": "设计原则", "level": 2},
                {"id": "2.2", "title": "总体架构", "level": 2},
                {"id": "2.3", "title": "技术路线", "level": 2},
            ]},
            {"id": "3", "title": "详细设计方案（核心响应区）", "level": 1},
            {"id": "4", "title": "实施方案", "level": 1},
            {"id": "5", "title": "售后服务方案", "level": 1},
            {"id": "6", "title": "培训方案", "level": 1},
            {"id": "7", "title": "附件", "level": 1},
        ]
