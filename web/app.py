"""BidCraft Web 首页。

启动方式（勿用 import 启动）::

    python run.py web
    # 等价于：streamlit run web/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from web.common import get_config_cached, get_pipeline, render_sidebar  # noqa: E402

st.set_page_config(page_title="BidCraft — AI 投标文件编写系统", page_icon="📄", layout="wide")

render_sidebar()

st.title("BidCraft — AI 投标文件编写系统")
st.caption("Release R0.1 ｜ 需求驱动 · 配置驱动 · 规则权威")

config = get_config_cached()

col1, col2, col3, col4 = st.columns(4)
col1.metric("投标文档类型", len(config.bid_document_types()))
col2.metric("知识库", 6)
col3.metric("Prompt 模板", 15)
col4.metric("MUST 关键词", len(config.requirement_classification.levels.get("MUST", [])))

st.divider()

left, right = st.columns([3, 2])

with left:
    st.subheader("处理流程")
    st.markdown(
        """
        1. **招标解析** — 上传招标文件，解析并提取需求点（响应点）
        2. **需求审核** — 确认 `needs_review` 高亮的存疑需求（**未处理完会阻断生成**）
        3. **方案生成** — 一键生成 16 种投标文档
        4. **合规检查** — 响应完整性 + 合规规则 + 模拟评标
        """
    )

    st.subheader("使用姿势")
    st.code(
        "python run.py parse --file 招标文件.pdf\n"
        "python run.py generate --project-id <ID> --doc-types DOC-06\n"
        "python run.py check --project-id <ID>\n"
        "python run.py web",
        language="bash",
    )

with right:
    st.subheader("知识库状态")
    pipeline = get_pipeline()
    try:
        stats = pipeline.knowledge.list_knowledge_bases()
        st.dataframe(
            [{"知识库": item["name"], "条目数": item["count"]} for item in stats],
            width="stretch",
        )
    except Exception as exc:  # noqa: BLE001 - 知识库不可用不影响页面
        st.warning(f"知识库暂不可用：{exc}")

    st.subheader("关键约束")
    st.info(
        "**硬门禁**：存在待复核需求时，方案生成会被阻断。\n\n"
        f"当前状态：{'已启用' if config.requirement_classification.review_gate.enabled else '已关闭'}"
    )

st.divider()
st.caption(
    "待确认项（详见 README）：7 种需求识别类型、关键词表完备性、Embedding 选型、"
    "MinerU 端点与计价等 —— 均以默认值运行，确认后改配置即可生效。"
)
