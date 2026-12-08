"""统一入口：直播台 + 回听台。

启动（Python 3.13 环境）：
    D:\\Python_\\python.exe -m streamlit run d:\\ayuyin\\MeetingMinutes\\home.py

两个页面都只依赖 streamlit，跑在同一个解释器里，所以合成一个入口、侧边栏切换。
采集与识别仍然由直播台拉起独立的 live_worker.py（yolov8 环境），本页不加载模型。

单独运行也可以：
    streamlit run live_app.py     # 只有直播台
    streamlit run app.py          # 只有回听台
"""

from __future__ import annotations

import streamlit as st

import app as replay_page
import live_app as live_page

PAGES = ("直播台", "回听台")

st.set_page_config(page_title="会议纪要助手", layout="wide")

with st.sidebar:
    page = st.radio("页面", PAGES, horizontal=True, label_visibility="collapsed")
    st.divider()

if page == "直播台":
    live_page.render_page()
else:
    replay_page.render_page()
