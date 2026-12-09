"""Shared presentation for the live and replay workspaces."""

from html import escape
from pathlib import Path

import streamlit as st

def configure_page(title: str) -> None:
    st.set_page_config(page_title=title, layout="wide", initial_sidebar_state="auto")
    style = Path(__file__).with_name("workspace.css").read_text(encoding="utf-8")
    st.html(f"<style>{style}</style>")


def workspace_brand() -> None:
    st.html(
        "<div class='meeting-brand'><span class='meeting-symbol' aria-hidden='true'>"
        "<i></i><i></i><i></i><i></i><i></i></span>"
        "<span>会议纪要助手</span></div>"
    )


def page_heading(title: str, description: str) -> None:
    st.html(
        f"<div class='meeting-page-heading'><h1>{escape(title)}</h1>"
        f"<p>{escape(description)}</p></div>"
    )


def empty_state(title: str, description: str) -> None:
    st.html(
        "<section class='meeting-empty'><span class='meeting-symbol' aria-hidden='true'>"
        "<i></i><i></i><i></i><i></i><i></i></span>"
        f"<h2>{escape(title)}</h2><p>{escape(description)}</p></section>"
    )


def fmt_clock(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, seconds = divmod(remainder, 60)
    clock = f"{minutes:02d}:{seconds:02d}"
    return f"{hours:02d}:{clock}" if hours else clock


def session_summary(
    label: str,
    title: str,
    status: str,
    status_tone: str,
    metrics: list[tuple[str, str]],
) -> None:
    items = "".join(
        f"<div><dt>{escape(name)}</dt><dd>{escape(value)}</dd></div>"
        for name, value in metrics
    )
    st.html(
        "<section class='meeting-summary'><div class='meeting-summary-head'>"
        f"<div><p>{escape(label)}</p><h2 title='{escape(title)}'>{escape(title)}</h2></div>"
        f"<span class='meeting-status {status_tone}'>{escape(status)}</span></div>"
        f"<dl class='meeting-metrics'>{items}</dl></section>"
    )
