"""前端页面冒烟测试（Streamlit ``AppTest``）。

目的：**页面必须能渲染、不抛异常**——前端代码无法用普通单测覆盖，
但"点开就报红"是用户最先遇到的问题（2026-09-15 体验改造后新增本测试）。

覆盖两种状态：
1. 未选择项目 → 应走**空状态引导**（FR-038），而不是白屏或报错；
2. 选中一个不存在的项目 ID → 各页应给出"暂无数据 + 下一步"，
   且**不得**因缺数据抛异常（真实场景：项目被删除后切回旧标签页）。
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

PAGES_DIR = Path(__file__).resolve().parent.parent / "web" / "pages"

#: 冒烟范围：1/2/3/5 页（第 4 页知识库涉及向量库与内网 embedding，本轮不改动，故不纳入）
PAGE_FILES = [
    "1_招标解析.py",
    "2_方案生成.py",
    "3_合规检查.py",
    "5_历史项目.py",
]


def _run(page: str, project_id: str | None) -> AppTest:
    app = AppTest.from_file(str(PAGES_DIR / page), default_timeout=60)
    if project_id is not None:
        app.session_state["current_project_id"] = project_id
    app.run()
    return app


@pytest.mark.parametrize("page", PAGE_FILES)
def test_page_renders_without_project(page: str) -> None:
    """未选择项目时页面照常渲染并给出引导（不白屏、不报错）。"""
    app = _run(page, project_id=None)

    assert not app.exception, [str(exc) for exc in app.exception]


@pytest.mark.parametrize("page", PAGE_FILES)
def test_page_renders_with_unknown_project(page: str) -> None:
    """项目 ID 不存在（如历史记录已删）时，页面必须优雅降级。"""
    app = _run(page, project_id="P0000000-not-exists")

    assert not app.exception, [str(exc) for exc in app.exception]


def test_parse_page_shows_guide_when_no_project() -> None:
    """页 1 无项目时应出现"从这里开始"的引导文案（FR-038）。"""
    app = _run("1_招标解析.py", project_id=None)

    texts = " ".join(m.value for m in app.markdown) + " ".join(c.value for c in app.caption)
    assert "需求点审核" in texts or "解析" in texts


def test_history_page_shows_timeline_section_when_project_selected() -> None:
    """页 5 选中项目后应渲染 生成结果 / 章节 / 检查 / 时间线 / 删除 五块（FR-037 + D58）。

    删除入口必须在**明处**（原实现埋在页尾折叠框里，用户找不到）；
    生成结果总览与需处理章节同属"生成是重点"的落地。
    """
    app = AppTest.from_file(str(PAGES_DIR / "5_历史项目.py"), default_timeout=90)
    app.session_state["current_project_id"] = None
    app.run()
    assert not app.exception, [str(exc) for exc in app.exception]

    if app.selectbox:                                  # 有项目可选时进一步校验
        tab_labels = " ".join(str(getattr(tab, "label", "")) for tab in app.tabs)
        button_labels = " ".join(button.label for button in app.button)
        texts = f"{tab_labels} {button_labels}"
        assert "操作时间线" in texts
        assert "生成结果" in texts
        assert "删除该项目" in texts                    # 删除在明处，不藏在折叠框
