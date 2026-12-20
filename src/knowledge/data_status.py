"""知识库数据状态自检（C24/FR-031 的可执行部分，零 LLM）。

**为什么需要它**：知识库里目前是**仓库自带的示例数据**（`"_example": true`），
但"示例数据"这件事此前只写在文档里——**界面与生成结果都不会提示**，
于是很容易把示例资质、示例业绩当成真实内容写进标书（D35 的对外口径也因此容易被违反）。

**怎么做**：扫描 `knowledge_base/` 各库的 JSON 文件，按"是否带 `_example` 标记"分类，
给出每个库的状态与一句**可直接展示**的结论：

| 状态 | 含义 |
|------|------|
| `placeholder` | 该库全部文件都是示例数据（不能作为投标依据） |
| `mixed` | 部分示例 + 部分真实 |
| `real` | 无示例标记（视为真实资料，仍需人工确认时效） |
| `empty` | 该库没有 JSON 文件 |

**边界**：这是**文件级**判断（`_example` 标记），不判断内容质量与时效——
时效由 FR-043 的知识库时效检查负责，质量需人工抽样（MV-07）。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from src.config import PROJECT_ROOT

#: 参与扫描的知识库目录（与 KnowledgeManager 的库名一致）
KB_BASE_DIRS: tuple[tuple[str, str], ...] = (
    ("company", "企业知识库"),
    ("project", "项目案例库"),
    ("material", "素材库"),
    ("industry", "行业库"),
    ("rule", "规则库"),
    ("template", "模板库"),
)

#: 生成**主要依赖**这些库（示例数据会直接影响标书内容）
CONTENT_CRITICAL_BASES = ("company", "project", "material", "industry")

_EXAMPLE_RE = re.compile(r'"_example"\s*:\s*true')

STATUS_LABELS = {
    "placeholder": "全部为示例数据",
    "mixed": "示例与真实资料混存",
    "real": "视为真实资料（需人工确认时效）",
    "empty": "空库",
}


@dataclass
class BaseStatus:
    """单个知识库的状态。"""

    name: str
    label: str
    files: int = 0
    example_files: int = 0
    status: str = "empty"
    examples: list[str] = field(default_factory=list)

    @property
    def status_label(self) -> str:
        return STATUS_LABELS.get(self.status, self.status)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "label": self.label, "files": self.files,
                "example_files": self.example_files, "status": self.status,
                "status_label": self.status_label, "examples": list(self.examples)}


def scan_knowledge_data(root: str | Path | None = None) -> dict[str, Any]:
    """扫描知识库数据状态，返回可直接展示的结论。

    Returns:
        ``{"bases": [...], "placeholder_bases": [name...], "has_real_content": bool,
        "is_placeholder": bool, "headline": str, "next_step": str}``
    """
    base_dir = Path(root) if root else PROJECT_ROOT / "knowledge_base"
    bases: list[BaseStatus] = []

    for name, label in KB_BASE_DIRS:
        directory = base_dir / name
        status = BaseStatus(name=name, label=label)
        if directory.is_dir():
            for path in sorted(directory.rglob("*.json")):
                status.files += 1
                try:
                    text = path.read_text(encoding="utf-8")
                except OSError as exc:                      # noqa: PERF203
                    logger.warning("知识库文件读取失败：{}（{}）", path, exc)
                    continue
                markers = len(_EXAMPLE_RE.findall(text))
                if markers:
                    status.example_files += 1
                    status.examples.append(f"{path.name}（{markers} 条示例标记）")
        if not status.files:
            status.status = "empty"
        elif status.example_files == status.files:
            status.status = "placeholder"
        elif status.example_files:
            status.status = "mixed"
        else:
            status.status = "real"
        bases.append(status)

    by_name = {item.name: item for item in bases}
    placeholder = [item.name for item in bases if item.status == "placeholder"]
    critical_placeholder = [name for name in CONTENT_CRITICAL_BASES
                            if by_name.get(name) and by_name[name].status == "placeholder"]
    #: 生成主要依赖的库里有"全示例"→ 视为知识库尚无真实内容
    is_placeholder = bool(critical_placeholder) or not any(
        by_name.get(name) and by_name[name].status in ("real", "mixed")
        for name in CONTENT_CRITICAL_BASES)

    if critical_placeholder:
        headline = ("知识库当前**没有真实内容**：" + "、".join(
            by_name[name].label for name in critical_placeholder)
            + " 全部为示例数据（`_example: true`）——生成的资质/业绩/案例不能作为投标依据")
    elif is_placeholder:
        headline = "知识库当前**没有真实内容**（企业/项目/素材/行业库均为空或未导入真实资料）"
    else:
        headline = "知识库已包含非示例资料（仍需人工确认时效与适用性）"

    return {
        "bases": [item.to_dict() for item in bases],
        "placeholder_bases": placeholder,
        "content_critical_placeholder": critical_placeholder,
        "has_real_content": not is_placeholder,
        "is_placeholder": is_placeholder,
        "headline": headline,
        "next_step": ("导入真实资料并清空示例数据（《10_部署运维文档》§3.4 红线清单）→ "
                      "复验时效字段 → 检索实测（MV-07）"),
    }


def print_status(root: str | Path | None = None) -> None:
    """CLI 输出（``python run.py kb-status``）。"""
    status = scan_knowledge_data(root)
    for item in status["bases"]:
        print(f"  {item['label']:<8} 文件 {item['files']:>2} 个"
              f"（示例 {item['example_files']}） → {item['status_label']}")
        for example in item["examples"][:3]:
            print(f"      · {example}")
    print()
    print(f"结论：{status['headline']}")
    if status["is_placeholder"]:
        print(f"下一步：{status['next_step']}")


def load_example_files(root: str | Path | None = None) -> list[str]:
    """列出全部**含示例标记**的知识库文件相对路径（供页面逐条展示）。"""
    base_dir = Path(root) if root else PROJECT_ROOT / "knowledge_base"
    files: list[str] = []
    for name, _label in KB_BASE_DIRS:
        directory = base_dir / name
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob("*.json")):
            try:
                text = path.read_text(encoding="utf-8")
            except OSError:
                continue
            if _EXAMPLE_RE.search(text):
                try:
                    markers = len(json.loads(text).get("_example_items", []))
                except (json.JSONDecodeError, AttributeError):
                    markers = 0
                count = len(_EXAMPLE_RE.findall(text)) or markers
                files.append(f"{name}/{path.name}（{count} 处示例标记）")
    return files
