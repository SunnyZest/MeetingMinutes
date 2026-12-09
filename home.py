"""统一入口。使用 run_app.ps1 或 streamlit run home.py 启动。"""

from __future__ import annotations

import streamlit as st

import app as replay_page
import live_app as live_page
from workspace_ui import configure_page, workspace_brand

PAGES = ("直播台", "回听台")
PAGE_ICONS = {"直播台": "graphic_eq", "回听台": "headphones"}

configure_page("会议纪要助手")

with st.sidebar:
    workspace_brand()
    page = st.radio(
        "工作台", PAGES, key="workspace_nav", label_visibility="collapsed", width="stretch",
        format_func=lambda name: f":material/{PAGE_ICONS[name]}: {name}",
    )
    st.html("<hr class='meeting-nav-rule'>")

if page == "直播台":
    live_page.render_page()
else:
    replay_page.render_page()
