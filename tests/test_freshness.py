"""知识库内容时效检查测试（FR-043 / C21）。"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

from src.knowledge.freshness import scan_freshness


def _write_kb(root: Path, entries: list[dict]) -> Path:
    kb = root / "company"
    kb.mkdir(parents=True, exist_ok=True)
    (kb / "qualifications.json").write_text(
        json.dumps(entries, ensure_ascii=False), encoding="utf-8")
    return root


def _today() -> date:
    return date(2026, 9, 16)


def test_expired_item_detected() -> None:
    root = _write_kb(Path(_root := __import__("tempfile").mkdtemp()), [
        {"id": "Q-001", "name": "过期证书", "valid_until": "2026-01-01"},
        {"id": "Q-002", "name": "有效证书", "valid_until": "2027-01-01"},
    ])

    report = scan_freshness(root, today=_today())

    assert report.passed is False
    assert len(report.expired) == 1
    assert report.expired[0].item_id == "Q-001"
    assert report.expired[0].days_left < 0
    assert report.ok_count == 1


def test_expiring_soon_within_warn_days() -> None:
    root = _write_kb(Path(__import__("tempfile").mkdtemp()), [
        {"id": "Q-010", "name": "临期证书",
         "valid_until": (_today() + timedelta(days=60)).isoformat()},
    ])

    report = scan_freshness(root, today=_today(), warn_days=90)

    assert not report.expired
    assert len(report.expiring_soon) == 1
    assert report.expiring_soon[0].days_left == 60


def test_items_without_valid_until_are_ignored() -> None:
    """未标注有效期的条目不参与时效判定（不猜，D38）。"""
    root = _write_kb(Path(__import__("tempfile").mkdtemp()), [
        {"id": "C-001", "name": "无有效期字段"},
        {"id": "C-002", "name": "无效日期格式", "valid_until": "2026年X月"},
    ])

    report = scan_freshness(root, today=_today())

    assert report.dated_items == 0
    assert report.passed


def test_multiple_kb_directories_scanned(tmp_path: Path) -> None:
    _write_kb(tmp_path, [{"id": "Q-001", "name": "过期", "valid_until": "2025-01-01"}])
    other = tmp_path / "project"
    other.mkdir(parents=True, exist_ok=True)
    (other / "cases.json").write_text(
        json.dumps([{"id": "P-001", "name": "临期案例",
                     "valid_until": (_today() + timedelta(days=30)).isoformat()}],
                   ensure_ascii=False), encoding="utf-8")

    report = scan_freshness(tmp_path, today=_today())

    assert report.scanned_files == 2
    assert report.expired[0].kb_id == "company"
    assert report.expiring_soon[0].kb_id == "project"


def test_non_list_json_is_tolerated(tmp_path: Path) -> None:
    root = tmp_path / "company"
    root.mkdir(parents=True, exist_ok=True)
    (root / "meta.json").write_text('{"not": "a list"}', encoding="utf-8")

    report = scan_freshness(root, today=_today())

    assert report.scanned_files == 1
    assert report.dated_items == 0
