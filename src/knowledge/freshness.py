"""知识库内容时效检查（FR-043 / C21，借鉴 Loopio/AutogenAI"内容新鲜度"）。

依据 D44/D47：知识库正式数据未导入期间本机制**先就位**——扫描的是
入库源文件（``knowledge_base/**/*.json``）中的 ``valid_until`` 字段，
真实资料导入后同样生效（结构化 JSON 数据源）。

三态：
- ``expired``      有效期已过（用过期资质投标 = 废标风险）；
- ``expiring_soon`` 距过期 ≤ ``warn_days`` 天（默认 90）；
- ``ok``           未过期或未标注有效期（不猜）。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

from loguru import logger

#: 临期告警阈值（天）
DEFAULT_WARN_DAYS = 90

#: 扫描的知识库目录（相对项目根）
KB_ROOT = Path("knowledge_base")


@dataclass
class FreshnessItem:
    """单条带有效期的知识库条目。"""

    file: str              # 相对路径（如 company/qualifications.json）
    kb_id: str             # 所属知识库（company / project / ...）
    item_id: str           # 条目 ID（如 Q-001）
    name: str
    valid_until: str       # 原始字符串（YYYY-MM-DD）
    days_left: int         # 剩余天数（负数=已过期）

    def to_dict(self) -> dict:
        return {
            "file": self.file, "kb_id": self.kb_id, "item_id": self.item_id,
            "name": self.name, "valid_until": self.valid_until,
            "days_left": self.days_left,
        }


@dataclass
class FreshnessReport:
    scanned_files: int = 0
    dated_items: int = 0
    expired: list[FreshnessItem] = field(default_factory=list)
    expiring_soon: list[FreshnessItem] = field(default_factory=list)
    ok_count: int = 0

    @property
    def passed(self) -> bool:
        return not self.expired

    def to_dict(self) -> dict:
        return {
            "scanned_files": self.scanned_files,
            "dated_items": self.dated_items,
            "expired": [i.to_dict() for i in self.expired],
            "expiring_soon": [i.to_dict() for i in self.expiring_soon],
            "ok_count": self.ok_count,
        }


def _parse_date(raw: str) -> date | None:
    """解析 YYYY-MM-DD（容许斜杠与时间后缀）；解析不了返回 None（不猜）。"""
    text = str(raw).strip()[:10].replace("/", "-")
    for fmt in ("%Y-%m-%d",):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def _iter_items(path: Path):
    """遍历 JSON 文件中的条目（顶层数组或对象数组字段）。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return
    items = data if isinstance(data, list) else []
    for entry in items:
        if isinstance(entry, dict):
            yield entry


def scan_freshness(kb_root: Path | str | None = None, today: date | None = None,
                   warn_days: int = DEFAULT_WARN_DAYS) -> FreshnessReport:
    """扫描知识库 JSON 数据源中带 ``valid_until`` 的条目，输出三态时效报告。"""
    today = today or date.today()
    deadline = today + timedelta(days=warn_days)
    root = Path(kb_root) if kb_root else PROJECT_ROOT_LAZY()
    report = FreshnessReport()

    if not root.exists():
        logger.warning("知识库目录不存在: {}", root)
        return report

    for path in sorted(root.rglob("*.json")):
        if path.name.startswith("_"):
            continue
        report.scanned_files += 1
        relative = path.relative_to(root).as_posix()
        kb_id = relative.split("/")[0] if "/" in relative else "unknown"
        for entry in _iter_items(path):
            valid_until = entry.get("valid_until")
            if not valid_until:
                continue                          # 未标注有效期 → 不猜
            parsed = _parse_date(valid_until)
            if parsed is None:
                continue
            report.dated_items += 1
            item = FreshnessItem(
                file=relative, kb_id=kb_id,
                item_id=str(entry.get("id") or ""),
                name=str(entry.get("name") or entry.get("title") or ""),
                valid_until=str(valid_until),
                days_left=(parsed - today).days,
            )
            if parsed < today:
                report.expired.append(item)
            elif parsed <= deadline:
                report.expiring_soon.append(item)
            else:
                report.ok_count += 1

    report.expired.sort(key=lambda i: i.days_left)          # 最紧急在前
    report.expiring_soon.sort(key=lambda i: i.days_left)
    return report


def PROJECT_ROOT_LAZY() -> Path:
    """惰性取项目根（避免循环导入 src.config）。"""
    from src.config import PROJECT_ROOT

    return PROJECT_ROOT / KB_ROOT


def stamp() -> str:
    return time.strftime("%Y-%m-%d")
