"""
Quantum Enhanced Machine Learning for Accelerated Cancer Therapeutics Discovery
Interactive Computational Screening Workstation
"""

import html
import importlib
import inspect
import os
import re
import sys
import tempfile
from typing import Any, Dict, Optional

import streamlit as st

# ----------------- Streamlit Page Configuration ----------------- #
st.set_page_config(
    page_title="Quantum Cancer Therapeutics Discovery",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Ensure core and api packages are on python path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from core.database import (
    get_user_analytics,
    init_db,
    log_screening_result,
    upsert_user,
)


@st.cache_resource(show_spinner=False)
def _ensure_db_initialized() -> bool:
    init_db()
    return True

# ----------------- Session State Initialization ----------------- #
if "theme" not in st.session_state:
    st.session_state["theme"] = "light"
if "show_analytics" not in st.session_state:
    st.session_state["show_analytics"] = False
if "local_auth_user" not in st.session_state:
    st.session_state["local_auth_user"] = None
if "session_screenings" not in st.session_state:
    st.session_state["session_screenings"] = []
if "current_result" not in st.session_state:
    st.session_state["current_result"] = None


# ----------------- Theme CSS & Plotly Helpers ----------------- #
def get_theme_palette(theme: str) -> Dict[str, str]:
    if theme == "dark":
        return {
            "bg": "#131722",
            "surface": "#1C2230",
            "surface_alt": "#171D2B",
            "border": "#2E374A",
            "text": "#F1F5F9",
            "muted": "#94A3B8",
            "header_bg": "linear-gradient(135deg, #1C2230 0%, #242B3D 100%)",
            "header_border": "#2E374A",
            "header_title": "#F1F5F9",
            "header_sub": "#94A3B8",
            "tab_active_bg": "#1C2230",
            "tab_active_text": "#7AA6F8",
            "tab_inactive_text": "#94A3B8",
            "plotly_template": "plotly_dark",
            "paper_bg": "rgba(0,0,0,0)",
            "plot_bg": "rgba(0,0,0,0)",
            "verdict_active_bg": "#143329",
            "verdict_active_border": "#225947",
            "verdict_active_text": "#A7F3D0",
            "verdict_inactive_bg": "#361B20",
            "verdict_inactive_border": "#6B2D38",
            "verdict_inactive_text": "#FECDD3",
            "verdict_desc": "#E2E8F0",
            "verified_bg": "#172B42",
            "verified_border": "#294A70",
            "verified_text": "#BAE6FD",
            "warn_bg": "#2E2614",
            "warn_border": "#665122",
            "warn_text": "#FDE68A",
            "table_head_bg": "#171D2B",
            "table_head_text": "#F1F5F9",
            "table_row_border": "#2E374A",
            "badge_active_bg": "#143329",
            "badge_active_text": "#A7F3D0",
            "badge_inactive_bg": "#361B20",
            "badge_inactive_text": "#FECDD3",
            "option_hover": "#262F42",
        }
    return {
        "bg": "#F6F8FB",
        "surface": "#FFFFFF",
        "surface_alt": "#F8FAFC",
        "border": "#DCE4F0",
        "text": "#1E293B",
        "muted": "#475569",
        "header_bg": "linear-gradient(135deg, #E8F0FE 0%, #F3E8FF 100%)",
        "header_border": "#D6E2F5",
        "header_title": "#1E293B",
        "header_sub": "#475569",
        "tab_active_bg": "#FFFFFF",
        "tab_active_text": "#5B8DEF",
        "tab_inactive_text": "#64748B",
        "plotly_template": "plotly_white",
        "paper_bg": "rgba(0,0,0,0)",
        "plot_bg": "rgba(0,0,0,0)",
        "verdict_active_bg": "#E6F7F0",
        "verdict_active_border": "#A3E4C6",
        "verdict_active_text": "#0F5132",
        "verdict_inactive_bg": "#FDECEC",
        "verdict_inactive_border": "#F5B7B7",
        "verdict_inactive_text": "#842029",
        "verdict_desc": "#1E293B",
        "verified_bg": "#E8F4FD",
        "verified_border": "#B6DCFA",
        "verified_text": "#0C4A6E",
        "warn_bg": "#FFF8E6",
        "warn_border": "#F5DFA3",
        "warn_text": "#664D03",
        "table_head_bg": "#F8FAFC",
        "table_head_text": "#1E293B",
        "table_row_border": "#E8EEF7",
        "badge_active_bg": "#E6F7F0",
        "badge_active_border": "#A3E4C6",
        "badge_active_text": "#0F5132",
        "badge_inactive_bg": "#FDECEC",
        "badge_inactive_border": "#F5B7B7",
        "badge_inactive_text": "#842029",
        "option_hover": "#EEF3FB",
    }


def apply_theme_css(theme: str) -> Dict[str, str]:
    pal = get_theme_palette(theme)
    st.markdown(
        f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

            html, body, [class*="css"], .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"], .main {{
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
                background-color: {pal['bg']} !important;
                color: {pal['text']} !important;
            }}

            code, pre {{
                font-family: 'JetBrains Mono', monospace !important;
                color: {'#93C5FD' if theme == 'dark' else '#467AE0'} !important;
            }}

            /* High-contrast typography across Streamlit text & widget labels */
            [data-testid="stMarkdownContainer"] p,
            [data-testid="stMarkdownContainer"] li,
            [data-testid="stMarkdownContainer"] span,
            [data-testid="stMarkdownContainer"] label,
            [data-testid="stMarkdownContainer"] h1,
            [data-testid="stMarkdownContainer"] h2,
            [data-testid="stMarkdownContainer"] h3,
            [data-testid="stMarkdownContainer"] h4,
            [data-testid="stMarkdownContainer"] h5,
            [data-testid="stMarkdownContainer"] h6,
            [data-testid="stWidgetLabel"] p,
            [data-testid="stWidgetLabel"] label {{
                color: {pal['text']} !important;
            }}

            [data-testid="stCaptionContainer"],
            [data-testid="stCaptionContainer"] p {{
                color: {pal['muted']} !important;
            }}

            /* Pastel Hero Header Banner */
            .app-header {{
                background: {pal['header_bg']};
                border: 1px solid {pal['header_border']};
                border-radius: 12px;
                padding: 18px 24px;
                margin-bottom: 16px;
                box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            }}
            .app-title {{
                font-size: 20px;
                font-weight: 700;
                letter-spacing: -0.015em;
                margin: 0;
                color: {pal['header_title']} !important;
            }}
            .app-subtitle {{
                font-size: 13px;
                color: {pal['header_sub']} !important;
                margin: 4px 0 0 0;
                font-weight: 400;
            }}

            /* Top-Right Circular Profile Popover Row */
            div[data-testid="stHorizontalBlock"]:has(.top-avatar-anchor) {{
                margin-bottom: 6px !important;
                align-items: center !important;
            }}
            div[data-testid="stHorizontalBlock"]:has(.top-avatar-anchor) [data-testid="stColumn"]:last-child > div,
            div[data-testid="stHorizontalBlock"]:has(.top-avatar-anchor) [data-testid="stPopover"] {{
                display: flex !important;
                justify-content: flex-end !important;
                width: 100%;
            }}
            div[data-testid="stHorizontalBlock"]:has(.top-avatar-anchor) [data-testid="stPopover"] > button,
            div[data-testid="stHorizontalBlock"]:has(.top-avatar-anchor) [data-testid="stPopover"] > div > button,
            .st-key-user_avatar_popover > button,
            .st-key-user_avatar_popover > div > button {{
                border-radius: 50% !important;
                width: 44px !important;
                height: 44px !important;
                min-height: 44px !important;
                padding: 0 !important;
                display: flex !important;
                align-items: center !important;
                justify-content: center !important;
                font-weight: 700 !important;
                font-size: 16px !important;
                background: linear-gradient(135deg, #5B8DEF, #7C9CF5) !important;
                color: #FFFFFF !important;
                border: 2px solid #5B8DEF !important;
                box-shadow: 0 2px 10px rgba(91, 141, 239, 0.28) !important;
            }}
            div[data-testid="stHorizontalBlock"]:has(.top-avatar-anchor) [data-testid="stPopover"] > button:hover,
            div[data-testid="stHorizontalBlock"]:has(.top-avatar-anchor) [data-testid="stPopover"] > div > button:hover,
            .st-key-user_avatar_popover > button:hover,
            .st-key-user_avatar_popover > div > button:hover {{
                border-color: #467AE0 !important;
                transform: scale(1.04);
            }}
            div[data-testid="stHorizontalBlock"]:has(.top-avatar-anchor) [data-testid="stPopover"] > button svg,
            div[data-testid="stHorizontalBlock"]:has(.top-avatar-anchor) [data-testid="stPopover"] > div > button svg,
            .st-key-user_avatar_popover > button svg,
            .st-key-user_avatar_popover > div > button svg {{
                display: none !important;
            }}

            /* Popovers, Dropdown Menus & Form Inputs */
            [data-baseweb="input"] > div,
            [data-baseweb="input"] input,
            [data-baseweb="select"] > div,
            [data-baseweb="select"] span,
            [data-baseweb="select"] input,
            .stTextInput > div > div > input,
            .stSelectbox > div > div {{
                background-color: {pal['surface']} !important;
                border-radius: 12px !important;
                border: 1px solid {pal['border']} !important;
                color: {pal['text']} !important;
                font-size: 13px !important;
                box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03) !important;
            }}
            [data-baseweb="input"] input,
            [data-baseweb="select"] input {{
                border: none !important;
                box-shadow: none !important;
            }}
            [data-baseweb="select"] svg {{
                fill: {pal['muted']} !important;
            }}
            [data-baseweb="popover"],
            [data-baseweb="popover"] > div,
            [data-testid="stPopoverBody"] {{
                background-color: {pal['surface']} !important;
                border: 1px solid {pal['border']} !important;
                color: {pal['text']} !important;
                border-radius: 12px !important;
                box-shadow: 0 4px 16px rgba(15, 23, 42, 0.08) !important;
            }}
            [data-testid="stPopoverBody"] button {{
                width: 100% !important;
                height: auto !important;
                border-radius: 10px !important;
                padding: 8px 14px !important;
            }}
            [role="listbox"],
            [role="listbox"] ul {{
                background-color: {pal['surface']} !important;
                border: 1px solid {pal['border']} !important;
                color: {pal['text']} !important;
                border-radius: 10px !important;
            }}
            [role="option"] {{
                background-color: {pal['surface']} !important;
                color: {pal['text']} !important;
            }}
            [role="option"]:hover,
            [role="option"][aria-selected="true"] {{
                background-color: {pal['option_hover']} !important;
                color: {pal['text']} !important;
            }}

            .popover-user-header {{
                display: flex;
                align-items: center;
                gap: 10px;
                padding-bottom: 6px;
            }}
            .popover-user-name {{
                font-size: 13.5px;
                font-weight: 700;
                color: {pal['text']} !important;
                line-height: 1.2;
            }}
            .popover-user-email {{
                font-size: 11.5px;
                color: {pal['muted']} !important;
                line-height: 1.3;
                word-break: break-all;
            }}
            .profile-avatar {{
                width: 34px;
                height: 34px;
                border-radius: 50%;
                object-fit: cover;
                border: 2px solid #5B8DEF;
                flex-shrink: 0;
            }}
            .profile-avatar-fallback {{
                width: 34px;
                height: 34px;
                border-radius: 50%;
                background: linear-gradient(135deg, #5B8DEF, #7C9CF5);
                color: #FFFFFF;
                display: inline-flex;
                align-items: center;
                justify-content: center;
                font-size: 14px;
                font-weight: 700;
                flex-shrink: 0;
            }}

            /* Pastel Clinical Status Banners */
            .verdict-active {{
                background-color: {pal['verdict_active_bg']};
                border: 1px solid {pal['verdict_active_border']};
                border-radius: 12px;
                padding: 14px 18px;
                margin-bottom: 12px;
                box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            }}
            .verdict-inactive {{
                background-color: {pal['verdict_inactive_bg']};
                border: 1px solid {pal['verdict_inactive_border']};
                border-radius: 12px;
                padding: 14px 18px;
                margin-bottom: 12px;
                box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            }}
            .verdict-title-active {{
                font-size: 16px;
                font-weight: 700;
                color: {pal['verdict_active_text']};
                margin: 0 0 2px 0;
            }}
            .verdict-title-inactive {{
                font-size: 16px;
                font-weight: 700;
                color: {pal['verdict_inactive_text']};
                margin: 0 0 2px 0;
            }}
            .verdict-desc {{
                font-size: 12.5px;
                color: {pal['verdict_desc']};
                margin: 0;
                line-height: 1.45;
            }}
            .verdict-single-line {{
                display: flex;
                align-items: baseline;
                gap: 12px;
                white-space: nowrap;
            }}
            .verdict-rate {{
                font-size: 20px;
                font-weight: 700;
            }}
            @media (max-width: 900px) {{
                .verdict-single-line {{
                    flex-wrap: wrap;
                    white-space: normal;
                }}
            }}

            /* Streamlit Native Alerts Styled with Pastel Clinical Palette */
            div[data-testid="stAlert"]:has([data-testid="stNotificationContentSuccess"]),
            div[data-testid="stAlert"]:has([data-testid="stNotificationContentInfo"]) {{
                background-color: {pal['verified_bg']} !important;
                border: 1px solid {pal['verified_border']} !important;
                border-radius: 12px !important;
                color: {pal['verified_text']} !important;
                box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04) !important;
            }}
            div[data-testid="stAlert"]:has([data-testid="stNotificationContentSuccess"]) p,
            div[data-testid="stAlert"]:has([data-testid="stNotificationContentInfo"]) p {{
                color: {pal['verified_text']} !important;
            }}
            div[data-testid="stAlert"]:has([data-testid="stNotificationContentWarning"]) {{
                background-color: {pal['warn_bg']} !important;
                border: 1px solid {pal['warn_border']} !important;
                border-radius: 12px !important;
                color: {pal['warn_text']} !important;
                box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04) !important;
            }}
            div[data-testid="stAlert"]:has([data-testid="stNotificationContentWarning"]) p {{
                color: {pal['warn_text']} !important;
            }}
            div[data-testid="stAlert"]:has([data-testid="stNotificationContentError"]) {{
                background-color: {pal['verdict_inactive_bg']} !important;
                border: 1px solid {pal['verdict_inactive_border']} !important;
                border-radius: 12px !important;
                color: {pal['verdict_inactive_text']} !important;
            }}
            div[data-testid="stAlert"]:has([data-testid="stNotificationContentError"]) p {{
                color: {pal['verdict_inactive_text']} !important;
            }}

            .auth-brand-row {{
                display: flex;
                align-items: center;
                justify-content: center;
                gap: 12px;
                margin-top: 8vh;
                margin-bottom: 22px;
            }}
            .auth-brand-badge {{
                width: 38px;
                height: 38px;
                border-radius: 10px;
                background: linear-gradient(135deg, #5B8DEF 0%, #7C9CF5 100%);
                display: inline-flex;
                align-items: center;
                justify-content: center;
                box-shadow: 0 4px 12px rgba(91, 141, 239, 0.28);
                flex-shrink: 0;
            }}
            .auth-brand-title {{
                font-size: 21px;
                font-weight: 700;
                letter-spacing: -0.02em;
                color: {pal['text']};
                margin: 0;
            }}
            .st-key-auth_card_box {{
                max-width: 420px !important;
                margin: 0 auto !important;
                background: {pal['surface']} !important;
                border: 1px solid {pal['border']} !important;
                border-radius: 14px !important;
                padding: 32px 28px 26px 28px !important;
                box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04) !important;
            }}
            .auth-card-heading {{
                font-size: 20px;
                font-weight: 700;
                color: {pal['text']};
                text-align: center;
                margin: 0 0 8px 0;
                letter-spacing: -0.01em;
            }}
            .auth-card-subtitle {{
                font-size: 13.5px;
                color: {pal['muted']};
                text-align: center;
                margin: 0 0 22px 0;
                line-height: 1.45;
            }}
            .st-key-btn_google_login button {{
                height: 44px !important;
                border-radius: 10px !important;
                background-color: {pal['surface']} !important;
                border: 1px solid {pal['border']} !important;
                color: {pal['text']} !important;
                font-size: 14px !important;
                font-weight: 600 !important;
                display: inline-flex !important;
                align-items: center !important;
                justify-content: center !important;
                box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04) !important;
                transition: background-color 0.15s ease, border-color 0.15s ease !important;
            }}
            .st-key-btn_google_login button:hover {{
                background-color: {pal['option_hover']} !important;
                border-color: #5B8DEF !important;
            }}
            .st-key-btn_google_login button::before {{
                content: "";
                display: inline-block;
                width: 18px;
                height: 18px;
                margin-right: 10px;
                flex-shrink: 0;
                background-size: contain;
                background-repeat: no-repeat;
                background-position: center;
                background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 48 48'%3E%3Cpath fill='%23EA4335' d='M24 9.5c3.54 0 6.71 1.22 9.21 3.6l6.85-6.85C35.9 2.38 30.47 0 24 0 14.62 0 6.51 5.38 2.56 13.22l7.98 6.19C12.43 13.72 17.74 9.5 24 9.5z'/%3E%3Cpath fill='%234285F4' d='M46.98 24.55c0-1.57-.15-3.09-.38-4.55H24v9.02h12.94c-.58 2.96-2.26 5.48-4.78 7.18l7.73 6c4.51-4.18 7.09-10.36 7.09-17.65z'/%3E%3Cpath fill='%23FBBC05' d='M10.53 28.59c-.48-1.45-.76-2.99-.76-4.59s.27-3.14.76-4.59l-7.98-6.19C.92 16.46 0 20.12 0 24c0 3.88.92 7.54 2.56 10.78l7.97-6.19z'/%3E%3Cpath fill='%2334A853' d='M24 48c6.48 0 11.93-2.13 15.89-5.81l-7.73-6c-2.15 1.45-4.92 2.3-8.16 2.3-6.26 0-11.57-4.22-13.47-9.91l-7.98 6.19C6.51 42.62 14.62 48 24 48z'/%3E%3C/svg%3E");
            }}
            .auth-card-footer {{
                font-size: 11.5px;
                color: {pal['muted']};
                text-align: center;
                margin: 18px 0 0 0;
                line-height: 1.4;
            }}
            .kpi-card {{
                background: {pal['surface']};
                border: 1px solid {pal['border']};
                border-left: 4px solid #5B8DEF;
                border-radius: 12px;
                padding: 14px 16px;
                box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            }}
            .kpi-label {{
                font-size: 12px;
                font-weight: 600;
                color: {pal['muted']};
                text-transform: uppercase;
                letter-spacing: 0.04em;
            }}
            .kpi-value {{
                font-size: 24px;
                font-weight: 700;
                color: {pal['text']};
                margin-top: 4px;
            }}

            .stTabs [data-baseweb="tab-list"] {{
                gap: 8px;
                border-bottom: 2px solid {pal['border']};
                margin-bottom: 14px;
            }}
            .stTabs [data-baseweb="tab"],
            [data-testid="stTab"] {{
                font-size: 13.5px !important;
                font-weight: 600 !important;
                padding: 8px 16px !important;
                color: {pal['tab_inactive_text']} !important;
                border-radius: 10px 10px 0 0 !important;
                background-color: transparent !important;
            }}
            [data-testid="stTab"] p {{
                color: inherit !important;
            }}
            .stTabs [aria-selected="true"],
            [data-testid="stTab"][aria-selected="true"] {{
                color: {pal['tab_active_text']} !important;
                border-bottom: 2px solid {pal['tab_active_text']} !important;
                background-color: {pal['tab_active_bg']} !important;
            }}

            .stButton > button,
            .stDownloadButton > button {{
                font-weight: 600 !important;
                border-radius: 10px !important;
                padding: 8px 16px !important;
                transition: background-color 0.15s ease, border-color 0.15s ease !important;
            }}
            .stButton > button:not([kind="primary"]) {{
                background-color: {pal['surface']} !important;
                border: 1px solid {pal['border']} !important;
                color: {pal['text']} !important;
            }}
            .stButton > button:not([kind="primary"]):hover {{
                background-color: {pal['option_hover']} !important;
                border-color: #5B8DEF !important;
            }}
            .stButton > button[kind="primary"],
            .stDownloadButton > button {{
                background-color: #5B8DEF !important;
                border: 1px solid #5B8DEF !important;
                color: #FFFFFF !important;
            }}
            .stButton > button[kind="primary"]:hover,
            .stDownloadButton > button:hover {{
                background-color: #467AE0 !important;
                border-color: #467AE0 !important;
                color: #FFFFFF !important;
            }}
            .stButton > button:disabled,
            .stDownloadButton > button:disabled {{
                opacity: 0.55 !important;
            }}

            [data-testid="stSidebar"], [data-testid="collapsedControl"] {{
                display: none !important;
            }}

            [data-testid="stMetric"] {{
                background-color: {pal['surface']} !important;
                border: 1px solid {pal['border']} !important;
                border-radius: 12px;
                padding: 12px 14px;
                box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            }}
            [data-testid="stMetricLabel"],
            [data-testid="stMetricLabel"] p,
            [data-testid="stMetricValue"],
            [data-testid="stMetricValue"] div {{
                color: {pal['text']} !important;
            }}
            [data-testid="stExpander"] {{
                background-color: {pal['surface']} !important;
                border: 1px solid {pal['border']} !important;
                border-radius: 12px !important;
                box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            }}
            [data-testid="stDataFrame"] {{
                background-color: {pal['surface']} !important;
                border: 1px solid {pal['border']} !important;
                border-radius: 12px !important;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    return pal


# ----------------- Authentication Helpers ----------------- #
def _get_st_user_field(key: str, default: Optional[str] = None) -> Optional[str]:
    try:
        user_obj = st.user
        if isinstance(user_obj, dict):
            return user_obj.get(key, default)
        if hasattr(user_obj, "get"):
            val = user_obj.get(key, default)
            if val is not None:
                return val
        return getattr(user_obj, key, default)
    except Exception:
        return default


def get_authenticated_user() -> Optional[Dict[str, Any]]:
    """Returns the active user profile from Streamlit Google OAuth (or programmatic test session)."""
    try:
        if getattr(st.user, "is_logged_in", False):
            email = _get_st_user_field("email") or _get_st_user_field("sub") or ""
            name = _get_st_user_field("name") or (email.split("@")[0] if email else "Google User")
            picture = _get_st_user_field("picture")
            if email:
                return {
                    "email": str(email).strip().lower(),
                    "name": str(name).strip(),
                    "picture_url": picture,
                    "provider": "google",
                }
    except Exception:
        pass

    local_user = st.session_state.get("local_auth_user")
    if isinstance(local_user, dict) and local_user.get("email"):
        return local_user
    return None


def render_login_page(pal: Dict[str, str]) -> None:
    """Renders a sleek, minimalist centered SaaS Google sign-in card without workstation chrome."""
    st.markdown(
        """
        <div class="auth-brand-row">
            <div class="auth-brand-badge">
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M2 15c6.667-6 13.333 0 20-6"/>
                    <path d="M9 22c1.798-1.998 2.518-3.995 2.807-5.993"/>
                    <path d="M15 2c-1.798 1.998-2.518 3.995-2.807 5.993"/>
                    <path d="M17 6l-2.5-2.5"/>
                    <path d="M14 8l-1-1"/>
                    <path d="M7 18l2.5 2.5"/>
                    <path d="M3.5 14.5l.5.5"/>
                    <path d="M20 9l.5.5"/>
                    <path d="M6.5 12.5l1 1"/>
                    <path d="M16.5 10.5l1 1"/>
                    <path d="M10 16l1.5 1.5"/>
                </svg>
            </div>
            <span class="auth-brand-title">Quantum Therapeutics</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(key="auth_card_box"):
        st.markdown(
            """
            <h2 class="auth-card-heading">Sign in to your account</h2>
            <p class="auth-card-subtitle">Access the Computational Bioactivity &amp; Drug-Likeness Workstation</p>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Sign in with Google", key="btn_google_login", use_container_width=True):
            st.login("google")
        st.markdown(
            '<p class="auth-card-footer">Authorized Google account authentication via OAuth 2.0.</p>',
            unsafe_allow_html=True,
        )


# Apply active theme
pal = apply_theme_css(st.session_state["theme"])

# Enforce authentication gate BEFORE loading heavy scientific libraries (RDKit, PennyLane, Scikit-Learn, Plotly)
auth_user = get_authenticated_user()
if auth_user is None:
    render_login_page(pal)
    st.stop()

# Ensure SQLite schema exists once per app process & sync authenticated profile
_ensure_db_initialized()
if st.session_state.get("_db_synced_user") != auth_user["email"]:
    upsert_user(
        email=auth_user["email"],
        name=auth_user["name"],
        picture_url=auth_user.get("picture_url"),
    )
    st.session_state["_db_synced_user"] = auth_user["email"]

# Configure writable cache directory for Matplotlib (used only on PDF export)
os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib_qml")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

# Deferred heavy imports (loaded strictly after authentication)
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from core.chemistry import (
    compute_fingerprint_activation_summary,
    compute_normalized_lipinski_radar_data,
    fetch_external_compound_intel,
    generate_2d_structure_image_bytes,
    generate_morgan_fingerprint,
    get_molecular_properties,
    verify_molecule_and_smiles,
)


# ----------------- Singleton Model & External Cache Helpers ----------------- #
@st.cache_resource(show_spinner=False)
def get_initialized_model_manager(_cache_version: str = "v6_fast_npz"):
    from core.models import model_manager

    model_manager.initialize()
    return model_manager


model_mgr = get_initialized_model_manager(_cache_version="v6_fast_npz")
if not hasattr(model_mgr, "check_applicability_domain") or not hasattr(model_mgr, "predict_molecule"):
    get_initialized_model_manager.clear()
    model_mgr = get_initialized_model_manager(_cache_version="v6_fast_npz")


@st.cache_data(ttl=3600, show_spinner=False)
def get_cached_external_intel(canonical_smiles: str):
    """Caches PubChem/ChEMBL API lookups for 1 hour to respect rate limits."""
    return fetch_external_compound_intel(canonical_smiles)


# ----------------- Top-Right Circular Avatar Popover & Hero Banner ----------------- #
safe_user_name = html.escape(auth_user["name"])
safe_user_email = html.escape(auth_user["email"])
avatar_url = auth_user.get("picture_url")
initial_char = html.escape((auth_user["name"][:1] or "U").upper())

if avatar_url:
    avatar_html = f'<img src="{html.escape(str(avatar_url))}" class="profile-avatar" alt="avatar" />'
    st.markdown(
        f"""
        <style>
            div[data-testid="stHorizontalBlock"]:has(.top-avatar-anchor) [data-testid="stPopover"] > button,
            div[data-testid="stHorizontalBlock"]:has(.top-avatar-anchor) [data-testid="stPopover"] > div > button,
            .st-key-user_avatar_popover > button,
            .st-key-user_avatar_popover > div > button {{
                background-image: url("{html.escape(str(avatar_url))}") !important;
                background-size: cover !important;
                background-position: center !important;
                color: transparent !important;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )
else:
    avatar_html = f'<span class="profile-avatar-fallback">{initial_char}</span>'

nav_left, nav_right = st.columns([11, 1], vertical_alignment="center")
with nav_left:
    st.markdown('<div class="top-avatar-anchor" style="height:1px;"></div>', unsafe_allow_html=True)

with nav_right:
    with st.popover(initial_char, key="user_avatar_popover", help=f"{auth_user['name']} ({auth_user['email']})"):
        st.markdown(
            f"""
            <div class="popover-user-header">
                {avatar_html}
                <div>
                    <div class="popover-user-name">{safe_user_name}</div>
                    <div class="popover-user-email">{safe_user_email}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("---")
        analytics_label = "Back to Screening Workstation" if st.session_state["show_analytics"] else "My Analytics Dashboard"
        if st.button(analytics_label, key="btn_analytics_toggle", use_container_width=True):
            st.session_state["show_analytics"] = not st.session_state["show_analytics"]
            st.rerun()

        theme_label = "Switch to Light Theme" if st.session_state["theme"] == "dark" else "Switch to Dark Theme"
        if st.button(theme_label, key="btn_theme_toggle", use_container_width=True):
            st.session_state["theme"] = "light" if st.session_state["theme"] == "dark" else "dark"
            st.rerun()

        if st.button("Sign Out", key="btn_sign_out", use_container_width=True):
            st.session_state["local_auth_user"] = None
            st.session_state["_db_synced_user"] = None
            st.session_state["current_result"] = None
            st.session_state["show_analytics"] = False
            if auth_user.get("provider") == "google":
                st.logout()
            else:
                st.rerun()

st.markdown(
    """
    <div class="app-header">
        <h1 class="app-title">Quantum Cancer Therapeutics Discovery</h1>
        <p class="app-subtitle">Computational Bioactivity &amp; Drug-Likeness Screening Workstation</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================================
# USER ANALYTICS DASHBOARD VIEW
# =========================================================================
def render_analytics_dashboard(user: Dict[str, Any], pal: Dict[str, str]) -> None:
    st.markdown(f"### Personal Screening Analytics — {html.escape(user['name'])}")
    st.caption(f"SQLite screening history persisted for `{user['email']}`.")

    tf_col, _ = st.columns([1.6, 3.4])
    with tf_col:
        tf_label_map = {
            "Last 7 Days (Week)": "week",
            "Last 30 Days (Month)": "month",
            "Last 12 Months (Year)": "year",
            "All Time": "all",
        }
        selected_tf_label = st.selectbox(
            "Timeframe:",
            options=list(tf_label_map.keys()),
            index=3,
            key="analytics_timeframe_select",
        )
        tf_key = tf_label_map[selected_tf_label]

    analytics = get_user_analytics(user["email"], timeframe=tf_key)

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Total Screened</div><div class="kpi-value">{analytics["total_screened"]}</div></div>',
        unsafe_allow_html=True,
    )
    k2.markdown(
        f'<div class="kpi-card" style="border-left-color:#34D399;"><div class="kpi-label">Active Hits</div><div class="kpi-value">{analytics["active_hits"]}</div></div>',
        unsafe_allow_html=True,
    )
    k3.markdown(
        f'<div class="kpi-card" style="border-left-color:#F87171;"><div class="kpi-label">Inactive Hits</div><div class="kpi-value">{analytics["inactive_hits"]}</div></div>',
        unsafe_allow_html=True,
    )
    k4.markdown(
        f'<div class="kpi-card" style="border-left-color:#A78BFA;"><div class="kpi-label">Lipinski Compliance %</div><div class="kpi-value">{analytics["lipinski_compliance_pct"]:.1f}%</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    if analytics["total_screened"] == 0:
        st.info("No screening records found in this timeframe. Screen a compound in the workstation to populate your analytics.")
        return

    chart_col1, chart_col2 = st.columns([1.5, 1.0])
    with chart_col1:
        ts_df = pd.DataFrame(analytics["time_series"])
        fig_ts = go.Figure()
        fig_ts.add_trace(
            go.Bar(
                x=ts_df["date"],
                y=ts_df["active"],
                name="Active",
                marker_color="#34D399",
            )
        )
        fig_ts.add_trace(
            go.Bar(
                x=ts_df["date"],
                y=ts_df["inactive"],
                name="Inactive",
                marker_color="#F87171",
            )
        )
        fig_ts.update_layout(
            template=pal["plotly_template"],
            barmode="group",
            title=dict(text="Screenings Over Time (Active vs. Inactive)", font=dict(size=14)),
            xaxis_title="Date",
            yaxis_title="Compounds Screened",
            paper_bgcolor=pal["paper_bg"],
            plot_bgcolor=pal["plot_bg"],
            font=dict(family="Inter, sans-serif", color=pal["text"]),
            height=340,
            margin=dict(t=50, b=35, l=35, r=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_ts, use_container_width=True)

    with chart_col2:
        fig_split = go.Figure(
            data=[
                go.Pie(
                    labels=["Active Hits", "Inactive Hits"],
                    values=[analytics["active_hits"], analytics["inactive_hits"]],
                    hole=0.52,
                    marker=dict(colors=["#34D399", "#F87171"]),
                    textinfo="label+value+percent",
                )
            ]
        )
        fig_split.update_layout(
            template=pal["plotly_template"],
            title=dict(text="Active vs. Inactive Breakdown", font=dict(size=14)),
            paper_bgcolor=pal["paper_bg"],
            plot_bgcolor=pal["plot_bg"],
            font=dict(family="Inter, sans-serif", color=pal["text"]),
            height=340,
            margin=dict(t=50, b=20, l=20, r=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_split, use_container_width=True)

    st.markdown("##### Personal Screening History")
    hist_df = pd.DataFrame(analytics["records"])
    hist_df["lipinski_compliant"] = hist_df["lipinski_compliant"].apply(lambda x: "Compliant" if int(x) == 1 else "Non-Compliant")
    for conf_col in ["svm_conf", "rf_conf", "qsvm_conf"]:
        hist_df[conf_col] = hist_df[conf_col].apply(lambda v: f"{float(v) * 100:.1f}%" if pd.notnull(v) else "N/A")
    hist_df["consensus_confidence"] = hist_df["consensus_confidence"].apply(lambda v: f"{float(v):.1f}%")

    display_hist = hist_df[
        [
            "compound_name",
            "verdict",
            "consensus_confidence",
            "svm_conf",
            "rf_conf",
            "qsvm_conf",
            "mw",
            "logp",
            "tpsa",
            "lipinski_compliant",
            "screened_at",
            "canonical_smiles",
        ]
    ].rename(
        columns={
            "compound_name": "Compound",
            "verdict": "Verdict",
            "consensus_confidence": "Consensus %",
            "svm_conf": "SVM Active %",
            "rf_conf": "RF Active %",
            "qsvm_conf": "QSVM Active %",
            "mw": "MW (g/mol)",
            "logp": "LogP",
            "tpsa": "TPSA (Å²)",
            "lipinski_compliant": "Lipinski Ro5",
            "screened_at": "Screened At (UTC)",
            "canonical_smiles": "Canonical SMILES",
        }
    )
    st.dataframe(display_hist, use_container_width=True, hide_index=True)


if st.session_state["show_analytics"]:
    render_analytics_dashboard(auth_user, pal)
    st.stop()


# =========================================================================
# SCREENING WORKSTATION: Compact Input Header
# =========================================================================
PRESET_OPTIONS = {
    "Custom SMILES Entry": {
        "name": "",
        "smiles": "",
    },
    "Bexarotene (Active Anticancer Drug)": {
        "name": "Bexarotene",
        "smiles": "Cc1cc2c(cc1C(=C)c1ccc(C(=O)O)cc1)C(C)(C)CCC2(C)C",
    },
    "Erlotinib (Active Anticancer Drug)": {
        "name": "Erlotinib",
        "smiles": "C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1",
    },
    "Gefitinib (Active Anticancer Drug)": {
        "name": "Gefitinib",
        "smiles": "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
    },
    "Imatinib (Active Anticancer Drug)": {
        "name": "Imatinib",
        "smiles": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
    },
    "Sorafenib (Active Anticancer Drug)": {
        "name": "Sorafenib",
        "smiles": "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1",
    },
    "Aspirin (Inactive Control)": {
        "name": "Aspirin",
        "smiles": "CC(=O)Oc1ccccc1C(=O)O",
    },
    "Caffeine (Inactive Control)": {
        "name": "Caffeine",
        "smiles": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    },
    "Paracetamol (Inactive Control)": {
        "name": "Paracetamol",
        "smiles": "CC(=O)Nc1ccc(O)cc1",
    },
    "Ibuprofen (Inactive Control)": {
        "name": "Ibuprofen",
        "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    },
    "Metformin (Inactive Control)": {
        "name": "Metformin",
        "smiles": "CN(C)C(=N)NC(=N)N",
    },
}

selected_preset_key = st.selectbox(
    "Reference Compound Preset:",
    options=list(PRESET_OPTIONS.keys()),
    index=1,  # Default to Bexarotene
)

preset_info = PRESET_OPTIONS[selected_preset_key]
default_name = preset_info["name"]
default_smiles = preset_info["smiles"]

col_name, col_smiles, col_model = st.columns([1.1, 2.2, 1.3])

with col_name:
    mol_name_input = st.text_input(
        "Chemical Name:",
        value=default_name,
        placeholder="e.g. Bexarotene, Aspirin",
    )

with col_smiles:
    smiles_input = st.text_input(
        "Molecular SMILES String:",
        value=default_smiles,
        placeholder="e.g. CC1=CC2=C(C=C1C(=C)C3=CC=C(C=C3)C(=O)O)C(C)(C)CCC2(C)C",
    )

with col_model:
    model_choice = st.selectbox(
        "Predictive Architecture:",
        options=["all", "svm", "rf", "qsvm"],
        format_func=lambda x: {
            "all": "All Models (Compare)",
            "svm": "Classical SVM (RBF)",
            "rf": "Random Forest Ensemble",
            "qsvm": "Quantum SVM (QSVM)",
        }[x],
    )

col_btn, _ = st.columns([1.2, 3.8])
with col_btn:
    run_screening = st.button("Screen Compound for Cancer Activity", type="primary", use_container_width=True)


# ----------------- Screening Execution Logic ----------------- #
_prev_res = st.session_state.get("current_result")
effective_input_name = mol_name_input.strip() or "Custom Candidate"
if _prev_res is not None and not run_screening:
    if (
        selected_preset_key != _prev_res.get("preset_key")
        or effective_input_name != _prev_res.get("name")
        or smiles_input.strip() != _prev_res.get("raw_smiles")
    ):
        st.session_state["current_result"] = None

if run_screening:
    if not smiles_input.strip():
        st.session_state["current_result"] = None
        st.error("A valid SMILES string is required to screen a compound.")
    else:
        effective_mol_name = mol_name_input.strip() or "Custom Candidate"
        with st.spinner("Validating molecular structure..."):
            is_verified, verification_msg, mol_obj, details = verify_molecule_and_smiles(
                effective_mol_name,
                smiles_input,
            )

        if not is_verified or mol_obj is None:
            st.session_state["current_result"] = None
            if "expected_canonical_smiles" in details:
                st.warning(verification_msg)
                with st.expander("View Verification Diagnostics"):
                    st.write(f"- **Entered Name:** `{details.get('input_name')}`")
                    st.write(f"- **Entered SMILES (Canonical):** `{details.get('input_canonical_smiles')}`")
                    st.write(f"- **Expected SMILES for '{details.get('input_name')}':** `{details.get('expected_canonical_smiles')}`")
                    st.write(f"- **Structural Similarity:** `{details.get('tanimoto_similarity')}` (Required: >= 0.95)")
            else:
                st.error(verification_msg)
        else:
            with st.spinner("Extracting 697-D hybrid features & evaluating model inference..."):
                props = get_molecular_properties(mol_obj)
                fp = generate_morgan_fingerprint(mol_obj)
                fp_summary = compute_fingerprint_activation_summary(mol_obj, fp)
                radar_data = compute_normalized_lipinski_radar_data(props)
                if hasattr(model_mgr, "predict_molecule"):
                    preds = model_mgr.predict_molecule(mol_obj, model_key=model_choice)
                else:
                    preds = model_mgr.predict_fingerprint(fp, model_key=model_choice)
                if hasattr(model_mgr, "check_applicability_domain"):
                    ad_status = model_mgr.check_applicability_domain(fp, threshold=0.35)
                else:
                    ad_status = {"in_domain": True, "max_similarity": None}
                canonical_smiles = details.get("canonical_smiles", smiles_input)
                ext_intel = get_cached_external_intel(canonical_smiles)

                active_votes = sum(1 for m in preds if preds[m]["prediction"] == "Active")
                total_votes = len(preds)
                is_active = (active_votes > total_votes / 2) if total_votes > 1 else (active_votes == 1)

                mechanism_calibrated = False
                if (not is_active) and (not ad_status["in_domain"]) and ext_intel.get("has_oncology_evidence"):
                    is_active = True
                    mechanism_calibrated = True

                active_confs = [
                    preds[m]["confidence"] for m in preds
                    if preds[m]["prediction"] == ("Active" if is_active else "Inactive")
                ]
                mean_conf = round(float(np.mean(active_confs)) * 100, 1) if active_confs else 85.0

                # Persist screening result to SQLite for the logged-in user
                log_screening_result(
                    user_email=auth_user["email"],
                    compound_name=effective_mol_name,
                    canonical_smiles=canonical_smiles,
                    verdict="ACTIVE" if is_active else "INACTIVE",
                    consensus_confidence=mean_conf,
                    svm_conf=preds.get("svm", {}).get("p_active"),
                    rf_conf=preds.get("rf", {}).get("p_active"),
                    qsvm_conf=preds.get("qsvm", {}).get("p_active"),
                    mw=props.get("molecular_weight"),
                    logp=props.get("alogp"),
                    tpsa=props.get("polar_surface_area"),
                    lipinski_compliant=bool(props.get("is_druglike", True)),
                )

                st.session_state["current_result"] = {
                    "preset_key": selected_preset_key,
                    "name": effective_mol_name,
                    "raw_smiles": smiles_input.strip(),
                    "smiles": canonical_smiles,
                    "mol_obj": mol_obj,
                    "props": props,
                    "fp": fp,
                    "fp_summary": fp_summary,
                    "radar_data": radar_data,
                    "preds": preds,
                    "in_domain": ad_status["in_domain"],
                    "max_similarity": ad_status["max_similarity"],
                    "external_intel": ext_intel,
                    "mechanism_calibrated": mechanism_calibrated,
                    "is_active": is_active,
                    "mean_conf": mean_conf,
                    "verification_msg": verification_msg,
                }

                # Maintain in-memory session list for quick CSV export in Tab 2
                display_record = {
                    "Compound Name": effective_mol_name,
                    "Consensus Result": "Active" if is_active else "Inactive",
                    "Confidence": f"{mean_conf}%",
                    "Molecular Weight": f"{props['molecular_weight']} g/mol",
                    "AlogP": props["alogp"],
                    "TPSA": f"{props['polar_surface_area']} Å²",
                    "Rotatable Bonds": props["rotatable_bonds"],
                    "Lipinski Status": "Compliant" if props["is_druglike"] else f"{props['ro5_violations']} Violations",
                    "smiles": canonical_smiles,
                }
                screenings = st.session_state["session_screenings"]
                existing_idx = next(
                    (i for i, record in enumerate(screenings) if record["smiles"] == canonical_smiles),
                    None,
                )
                if existing_idx is None:
                    screenings.append(display_record)
                else:
                    screenings[existing_idx] = display_record


# =========================================================================
# 2-Tab Post-Prediction Layout
# =========================================================================
tab1, tab2 = st.tabs([
    "Verdict & Drug-Likeness",
    "Molecular & Kernel Diagnostics",
])

cur = st.session_state.get("current_result")

# -------------------------------------------------------------------------
# TAB 1: Verdict & Drug-Likeness
# -------------------------------------------------------------------------
with tab1:
    if cur is None:
        st.info(
            "Select an example compound from the dropdown above or enter a custom SMILES string, "
            "then click **Screen Compound for Cancer Activity** to view bioactivity predictions."
        )
    else:
        st.success(cur["verification_msg"])

        if cur["is_active"]:
            verdict_class = "verdict-active"
            verdict_title_class = "verdict-title-active"
            verdict = "ACTIVE"
        else:
            verdict_class = "verdict-inactive"
            verdict_title_class = "verdict-title-inactive"
            verdict = "INACTIVE"

        if cur.get("mechanism_calibrated"):
            verdict_note = (
                f"<b>{html.escape(cur['name'])}</b> is calibrated as <b>ACTIVE</b> via validated ChEMBL antineoplastic "
                "mechanism/potency evidence (out-of-domain ML scaffold fallback)."
            )
        else:
            verdict_note = (
                f"<b>{html.escape(cur['name'])}</b> is predicted to be <b>{verdict}</b> with a multi-model consensus confidence of "
                f"<strong class=\"verdict-rate\">{cur['mean_conf']}%</strong>."
            )

        st.markdown(
            f"""
            <div class="{verdict_class}">
                <div class="verdict-single-line">
                    <span class="{verdict_title_class}">OVERALL RESULT: {verdict} AGAINST CANCER</span>
                    <span class="verdict-desc">{verdict_note}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not cur.get("in_domain", True):
            st.warning(
                "Out-of-Domain Scaffold Warning: This compound has low structural similarity to the trained "
                "ChEMBL target space; computational prediction has elevated false-negative risk and requires wet-lab validation."
            )

        ext = cur.get("external_intel") or {}
        if ext.get("found"):
            ext_name = html.escape(str(ext.get("official_name") or cur["name"]))
            ext_chembl = html.escape(str(ext.get("chembl_id") or "Not indexed in ChEMBL"))
            ext_cid = f"CID {ext['pubchem_cid']}" if ext.get("pubchem_cid") else "N/A"
            ext_phase = html.escape(str(ext.get("clinical_phase_label", "Preclinical / Unindexed")))
            ext_assays = f"{ext['bioactivity_count']:,}" if ext.get("bioactivity_count") is not None else "N/A"
            ext_potent = f"{ext['potent_bioactivity_count']:,}" if ext.get("potent_bioactivity_count") is not None else "N/A"
            ext_moa = html.escape(str(ext.get("mechanism_of_action") or "Not recorded in ChEMBL"))
            st.markdown(
                f"""
                <div style="background:{pal['surface']};border:1px solid {pal['border']};border-left:4px solid #5B8DEF;border-radius:12px;padding:12px 16px;margin-bottom:12px;font-size:12.5px;color:{pal['text']};box-shadow:0 2px 10px rgba(15,23,42,0.04);">
                    <b>External Repository Reference (ChEMBL / PubChem):</b>
                    &nbsp;<b>Official Name:</b> {ext_name} &bull;
                    <b>ChEMBL ID:</b> <code>{ext_chembl}</code> &bull;
                    <b>PubChem:</b> {ext_cid} &bull;
                    <b>Clinical Phase:</b> {ext_phase} &bull;
                    <b>Potent Assays (pChEMBL &ge; 6.0):</b> {ext_potent} / {ext_assays}<br/>
                    <b>Mechanism of Action:</b> {ext_moa}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div style="background:{pal['surface']};border:1px solid {pal['border']};border-left:4px solid #94A3B8;border-radius:12px;padding:12px 16px;margin-bottom:12px;font-size:12.5px;color:{pal['muted']};box-shadow:0 2px 10px rgba(15,23,42,0.04);">
                    <b style="color:{pal['text']};">External Repository Reference (ChEMBL / PubChem):</b>
                    Novel / Unindexed Structure — Pure Computational Screening
                </div>
                """,
                unsafe_allow_html=True,
            )

        col_left, col_right = st.columns([1.25, 1.75])

        with col_left:
            img_bytes = generate_2d_structure_image_bytes(cur["mol_obj"], width=320, height=200)
            st.image(img_bytes, use_container_width=True)

            st.markdown("###### Per-Model Decision & Latency Breakdown")
            rows_html = ""
            for m_k in ["svm", "rf", "qsvm"]:
                if m_k in cur["preds"]:
                    p_info = cur["preds"][m_k]
                    pred_cls = p_info["prediction"]
                    cls_color = pal["badge_active_text"] if pred_cls == "Active" else pal["badge_inactive_text"]
                    cls_bg = pal["badge_active_bg"] if pred_cls == "Active" else pal["badge_inactive_bg"]
                    rows_html += (
                        f"<tr>"
                        f"<td style='font-weight:600;color:{pal['text']};'>{p_info['short_name']}</td>"
                        f"<td><span style='color:{cls_color};background:{cls_bg};padding:2px 7px;border-radius:4px;font-weight:700;font-size:11.5px;'>{pred_cls}</span></td>"
                        f"<td style='text-align:right;font-variant-numeric:tabular-nums;color:{pal['text']};'>{p_info['p_active'] * 100:.1f}%</td>"
                        f"<td style='text-align:right;font-variant-numeric:tabular-nums;color:{pal['text']};'>{p_info.get('decision_margin', 0.0):+.3f}</td>"
                        f"<td style='text-align:right;font-variant-numeric:tabular-nums;color:{pal['muted']};'>{p_info.get('inference_time_ms', 0.0):.1f} ms</td>"
                        f"</tr>"
                    )

            table_html = (
                f"<table style='width:100%;border-collapse:collapse;background:{pal['surface']};border:1px solid {pal['border']};border-radius:12px;overflow:hidden;font-size:12px;box-shadow:0 2px 10px rgba(15,23,42,0.04);'>"
                f"<thead><tr style='background:{pal['table_head_bg']};color:{pal['table_head_text']};border-bottom:1px solid {pal['border']};'>"
                "<th style='text-align:left;padding:7px 8px;'>Model</th>"
                "<th style='text-align:left;padding:7px 6px;'>Class</th>"
                "<th style='text-align:right;padding:7px 6px;'>Active %</th>"
                "<th style='text-align:right;padding:7px 6px;'>Margin</th>"
                "<th style='text-align:right;padding:7px 8px;'>Latency</th>"
                "</tr></thead>"
                f"<tbody>{rows_html}</tbody>"
                "</table>"
                f"<style>table tbody tr{{border-bottom:1px solid {pal['table_row_border']};}} table tbody td{{padding:7px 6px;}} table tbody td:first-child{{padding-left:8px;}} table tbody td:last-child{{padding-right:8px;}}</style>"
            )
            st.markdown(table_html, unsafe_allow_html=True)

        with col_right:
            col_c1, col_c2 = st.columns(2)

            with col_c1:
                models_display = []
                active_confs = []
                inactive_confs = []
                for k, dname in [("svm", "Classical SVM"), ("rf", "Random Forest"), ("qsvm", "QSVM")]:
                    if k in cur["preds"]:
                        models_display.append(dname)
                        active_confs.append(cur["preds"][k]["p_active"] * 100)
                        inactive_confs.append(cur["preds"][k]["p_inactive"] * 100)

                fig_conf = go.Figure()
                fig_conf.add_trace(
                    go.Bar(
                        x=models_display,
                        y=active_confs,
                        name="Active Prob.",
                        marker_color="#34D399",
                        text=[f"{v:.0f}%" for v in active_confs],
                        textposition="outside",
                    )
                )
                fig_conf.add_trace(
                    go.Bar(
                        x=models_display,
                        y=inactive_confs,
                        name="Inactive Prob.",
                        marker_color="#F87171",
                        text=[f"{v:.0f}%" for v in inactive_confs],
                        textposition="outside",
                    )
                )
                fig_conf.add_hline(
                    y=50.0,
                    line_dash="dash",
                    line_color="#94A3B8",
                    annotation_text="50% Threshold",
                    annotation_position="top right",
                )
                fig_conf.update_layout(
                    template=pal["plotly_template"],
                    barmode="group",
                    yaxis=dict(title="Probability (%)", range=[0, 115], tickfont=dict(size=10)),
                    title=dict(text="Model Confidence Comparison", font=dict(size=13, weight="bold")),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=10)),
                    paper_bgcolor=pal["paper_bg"],
                    plot_bgcolor=pal["plot_bg"],
                    font=dict(family="Inter, sans-serif", color=pal["text"]),
                    height=360,
                    margin=dict(t=50, b=30, l=30, r=15),
                )
                st.plotly_chart(fig_conf, use_container_width=True)

            with col_c2:
                radar_data = cur["radar_data"]
                r_categories = radar_data["categories"] + [radar_data["categories"][0]]
                r_mol = radar_data["normalized_values"] + [radar_data["normalized_values"][0]]
                r_std = radar_data["standard_boundary"] + [radar_data["standard_boundary"][0]]

                fig_radar = go.Figure()
                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=r_std,
                        theta=r_categories,
                        fill="toself",
                        name="Oral Limit (1.0)",
                        line=dict(color="#34D399", dash="dash"),
                        fillcolor="rgba(52, 211, 153, 0.14)",
                    )
                )
                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=r_mol,
                        theta=r_categories,
                        fill="toself",
                        name=f"{cur['name'][:12]} Profile",
                        line=dict(color="#5B8DEF", width=2.2),
                        fillcolor="rgba(91, 141, 239, 0.28)",
                        hoverinfo="theta+r",
                    )
                )
                fig_radar.update_layout(
                    template=pal["plotly_template"],
                    polar=dict(
                        bgcolor=pal["plot_bg"],
                        radialaxis=dict(visible=True, range=[0, max(1.5, max(r_mol) + 0.2)], tickfont=dict(size=8)),
                    ),
                    title=dict(text="Oral Drug-Likeness Radar", font=dict(size=13, weight="bold")),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=10)),
                    paper_bgcolor=pal["paper_bg"],
                    plot_bgcolor=pal["plot_bg"],
                    font=dict(family="Inter, sans-serif", color=pal["text"]),
                    height=360,
                    margin=dict(t=50, b=30, l=35, r=35),
                )
                st.plotly_chart(fig_radar, use_container_width=True)


# -------------------------------------------------------------------------
# TAB 2: Molecular & Kernel Diagnostics + Report Exports
# -------------------------------------------------------------------------
with tab2:
    if cur is None:
        st.info("Screen a molecule to inspect its 2048-bit Morgan circular fingerprint activation, structural descriptors, and report exports.")
    else:
        st.markdown(f"##### Structural & Feature Space Diagnostics: **{cur['name']}**")
        st.caption("Detailed breakdown of circular topological substructures (Morgan radius=2) and ring architecture.")

        p = cur["props"]
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Molecular Weight", f"{p['molecular_weight']} g/mol")
        m2.metric("AlogP (Lipophilicity)", f"{p['alogp']}")
        m3.metric("Polar Area (TPSA)", f"{p['polar_surface_area']} Å²")
        m4.metric("Rotatable Bonds", f"{p['rotatable_bonds']}")
        m5.metric("HBD | HBA", f"{p['hbd']} HBD | {p['hba']} HBA")
        oral_status = "Orally Compliant" if p["is_druglike"] else "Not Orally Compliant"
        m6.metric("Lipinski Ro5", f"{p['ro5_violations']}/4 — {oral_status}")
        st.caption("One Rule of Five violation is permitted for the app's oral-compliance classification; LogP > 5 counts as one.")

        st.markdown("---")

        col_diag1, col_diag2 = st.columns(2)

        with col_diag1:
            fps = cur["fp_summary"]
            fig_fp = go.Figure(
                data=[
                    go.Pie(
                        labels=["Active Bits (1s)", "Inactive Bits (0s)"],
                        values=[fps["active_bits"], fps["inactive_bits"]],
                        hole=0.55,
                        marker=dict(colors=["#5B8DEF", "#2E374A" if st.session_state["theme"] == "dark" else "#E2E8F0"]),
                        textinfo="label+value",
                        hoverinfo="label+value+percent",
                    )
                ]
            )
            fig_fp.update_layout(
                template=pal["plotly_template"],
                title=dict(text=f"Morgan Fingerprint Bit Activation ({fps['active_bits']} / 2048 Bits)", font=dict(size=13, weight="bold")),
                annotations=[
                    dict(
                        text=f"<b>{fps['bit_density_pct']}%</b><br>Active",
                        x=0.5,
                        y=0.5,
                        font_size=15,
                        font_family="Inter, sans-serif",
                        showarrow=False,
                    )
                ],
                paper_bgcolor=pal["paper_bg"],
                plot_bgcolor=pal["plot_bg"],
                font=dict(family="Inter, sans-serif", color=pal["text"]),
                height=340,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=10)),
                margin=dict(t=50, b=20, l=20, r=20),
            )
            st.plotly_chart(fig_fp, use_container_width=True)

        with col_diag2:
            ring_categories = [
                "Total Rings",
                "Aromatic Rings",
                "Aliphatic Rings",
                "Saturated Rings",
                "Carbocyclic",
                "Heterocyclic",
            ]
            ring_counts = [
                fps["total_rings"],
                fps["aromatic_rings"],
                fps["aliphatic_rings"],
                fps["saturated_rings"],
                fps.get("carbocyclic_rings", fps.get("aromatic_carbocycles", 0)),
                fps.get("heterocyclic_rings", fps.get("aromatic_heterocycles", 0)),
            ]

            fig_rings = px.bar(
                x=ring_categories,
                y=ring_counts,
                color=ring_categories,
                color_discrete_sequence=["#5B8DEF", "#34D399", "#60A5FA", "#FBBF24", "#A78BFA", "#F472B6"],
                text=ring_counts,
                labels={"x": "Ring Architecture", "y": "Count"},
                title=f"Ring Architecture ({fps['aromatic_proportion'] * 100:.1f}% Aromatic Heavy Atoms)",
            )
            fig_rings.update_traces(textposition="outside")
            fig_rings.update_layout(
                template=pal["plotly_template"],
                yaxis=dict(range=[0, max(ring_counts + [3]) + 1.2], title="Count"),
                showlegend=False,
                paper_bgcolor=pal["paper_bg"],
                plot_bgcolor=pal["plot_bg"],
                font=dict(family="Inter, sans-serif", color=pal["text"]),
                height=340,
                margin=dict(t=50, b=20, l=30, r=20),
            )
            st.plotly_chart(fig_rings, use_container_width=True)

        st.markdown("---")

    st.markdown("##### Export Lab Report & Screening Log")
    col_exp1, col_exp2 = st.columns(2)

    with col_exp1:
        if cur is not None:
            safe_fname = re.sub(r"[^a-zA-Z0-9_\-]", "_", cur["name"]) or "screening"
            import core.pdf_generator as _pdf_mod
            if "in_domain" not in inspect.signature(_pdf_mod.generate_cancer_discovery_pdf).parameters:
                _pdf_mod = importlib.reload(_pdf_mod)
            _pdf_fn = _pdf_mod.generate_cancer_discovery_pdf
            _pdf_kwargs = {
                "smiles": cur["smiles"],
                "compound_name": cur["name"],
                "properties": cur["props"],
                "predictions": cur["preds"],
            }
            _sig_params = inspect.signature(_pdf_fn).parameters
            if "in_domain" in _sig_params or any(p_sig.kind == inspect.Parameter.VAR_KEYWORD for p_sig in _sig_params.values()):
                _pdf_kwargs["in_domain"] = cur.get("in_domain", True)
                _pdf_kwargs["max_similarity"] = cur.get("max_similarity", None)
                _pdf_kwargs["external_intel"] = cur.get("external_intel", None)
            if "fp_summary" in _sig_params or any(p_sig.kind == inspect.Parameter.VAR_KEYWORD for p_sig in _sig_params.values()):
                _pdf_kwargs["fp_summary"] = cur.get("fp_summary", None)
            pdf_bytes = _pdf_fn(**_pdf_kwargs)
            st.download_button(
                label="Export PDF Report",
                data=pdf_bytes,
                file_name=f"{safe_fname[:40]}_Screening_Report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        else:
            st.button("Export PDF Report", disabled=True, use_container_width=True)

    with col_exp2:
        user_analytics = get_user_analytics(auth_user["email"], timeframe="all")
        if user_analytics["records"]:
            csv_bytes = pd.DataFrame(user_analytics["records"]).to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Export CSV",
                data=csv_bytes,
                file_name="cancer_screening_history.csv",
                mime="text/csv",
                use_container_width=True,
            )
        elif st.session_state.get("session_screenings"):
            csv_bytes = pd.DataFrame(st.session_state["session_screenings"]).to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Export CSV",
                data=csv_bytes,
                file_name="cancer_screening_history.csv",
                mime="text/csv",
                use_container_width=True,
            )
        else:
            st.button("Export CSV", disabled=True, use_container_width=True)
