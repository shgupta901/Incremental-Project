"""Nature-inspired calm insurance theme and HTML UI helpers for KnowledgeHub."""

from __future__ import annotations

import html
import streamlit as st

PALETTE = {
    "bg": "#F5EFE3",
    "surface": "#FFFDF7",
    "border": "#E3D9C3",
    "green": "#2F6B4F",
    "green_hover": "#245540",
    "forest": "#1F3D2E",
    "sage": "#A9C5A0",
    "gold": "#C9A66B",
    "text": "#2B2B2B",
    "muted": "#6B6B5E",
    "success": "#3E8E5A",
    "warning": "#D9A441",
    "danger": "#B5483A",
    "info": "#3B6E8F",
}

TONE_COLORS = {
    "success": ("#E6F4EA", "#2E6F44", "#B7DFC2"),
    "green": ("#E6F4EA", "#2F6B4F", "#B7DFC2"),
    "warning": ("#FDF4DC", "#8F6516", "#ECD18E"),
    "amber": ("#FDF4DC", "#8F6516", "#ECD18E"),
    "gold": ("#FBF3E4", "#8A6628", "#E6CFA3"),
    "danger": ("#FCEAE8", "#9B362A", "#EAB9B3"),
    "red": ("#FCEAE8", "#9B362A", "#EAB9B3"),
    "info": ("#E7F1F8", "#2B5673", "#BBD6E8"),
    "blue": ("#E7F1F8", "#2B5673", "#BBD6E8"),
    "sage": ("#EDF5EA", "#335938", "#C4DEC0"),
    "neutral": ("#F2ECE0", "#4E4E45", "#DDD3BE"),
}


def esc(value: object) -> str:
    """Escape text safely for HTML rendering."""
    return html.escape("" if value is None else str(value))


def inject_theme_css() -> None:
    """Inject custom CSS for cards, pill badges, rounded buttons, sidebar, and timelines."""
    st.markdown(
        f"""
        <style>
        /* Hide default Streamlit footer */
        footer {{ visibility: hidden; height: 0; }}
        .stApp {{
            background-color: {PALETTE['bg']};
            color: {PALETTE['text']};
        }}
        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
        }}
        /* Dark forest sidebar */
        section[data-testid="stSidebar"] {{
            background-color: {PALETTE['forest']};
            color: #F5EFE3;
        }}
        section[data-testid="stSidebar"] * {{
            color: #F5EFE3;
        }}
        section[data-testid="stSidebar"] input,
        section[data-testid="stSidebar"] select,
        section[data-testid="stSidebar"] [data-baseweb="select"] > div {{
            background-color: #294E3B !important;
            color: #FFFDF7 !important;
            border-color: #3E6B53 !important;
            border-radius: 10px !important;
        }}
        section[data-testid="stSidebar"] .stButton > button {{
            background-color: #294E3B !important;
            color: #FFFDF7 !important;
            border: 1px solid #3E6B53 !important;
            border-radius: 10px !important;
        }}
        section[data-testid="stSidebar"] .stButton > button:hover {{
            background-color: {PALETTE['green']} !important;
            border-color: {PALETTE['sage']} !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label {{
            padding: 0.42rem 0.7rem;
            border-radius: 10px;
            margin-bottom: 0.2rem;
            transition: background-color 0.15s ease;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
            background-color: {PALETTE['green']};
            border: 1px solid {PALETTE['sage']};
            font-weight: 600;
        }}
        /* Buttons */
        .stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{
            border-radius: 10px;
            border: 1px solid {PALETTE['border']};
            font-weight: 600;
            transition: all 0.15s ease;
        }}
        .stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {{
            background-color: {PALETTE['green']};
            color: #FFFDF7;
            border-color: {PALETTE['green']};
        }}
        .stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {{
            background-color: {PALETTE['green_hover']};
            border-color: {PALETTE['green_hover']};
        }}
        /* Inputs, expanders & tables */
        [data-testid="stExpander"] {{
            background-color: {PALETTE['surface']};
            border: 1px solid {PALETTE['border']};
            border-radius: 14px;
            box-shadow: 0 2px 8px rgba(31, 61, 46, 0.05);
        }}
        [data-testid="stDataFrame"] {{
            background-color: {PALETTE['surface']};
            border: 1px solid {PALETTE['border']};
            border-radius: 12px;
            padding: 0.25rem;
        }}
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {PALETTE['surface']};
            border-color: {PALETTE['border']} !important;
            border-radius: 14px !important;
            box-shadow: 0 3px 10px rgba(31, 61, 46, 0.05);
        }}
        /* Hero banner */
        .kh-hero {{
            background: linear-gradient(120deg, {PALETTE['forest']} 0%, {PALETTE['green']} 62%, #5D8E6D 100%);
            border-radius: 16px;
            padding: 1.25rem 1.6rem;
            margin-bottom: 1.25rem;
            color: #FFFDF7;
            box-shadow: 0 6px 18px rgba(31, 61, 46, 0.14);
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            flex-wrap: wrap;
        }}
        .kh-hero, .kh-hero h1, .kh-hero h2, .kh-hero h3, .kh-hero p, .kh-hero span {{
            color: #FFFFFF !important;
        }}
        .kh-hero-title {{
            font-size: 2.4rem;
            font-weight: 700;
            margin: 0;
            letter-spacing: -0.01em;
            color: #FFFFFF !important;
        }}
        .kh-hero-sub {{
            font-size: 0.96rem;
            margin: 0.2rem 0 0 0;
            color: #F5EFE3 !important;
        }}
        .kh-hero-pill {{
            background: rgba(255, 253, 247, 0.22);
            border: 1px solid rgba(255, 253, 247, 0.55);
            color: #FFFFFF !important;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            white-space: nowrap;
        }}
        /* Cards & badges */
        .kh-card {{
            background-color: {PALETTE['surface']};
            border: 1px solid {PALETTE['border']};
            border-radius: 14px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 3px 10px rgba(31, 61, 46, 0.05);
        }}
        .kh-card-title {{
            font-size: 1.02rem;
            font-weight: 700;
            color: {PALETTE['forest']};
            margin-bottom: 0.35rem;
        }}
        .kh-card-sub {{
            font-size: 0.84rem;
            color: {PALETTE['muted']};
            margin-bottom: 0.45rem;
        }}
        .kh-badge {{
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            line-height: 1.3;
            margin-right: 0.3rem;
        }}
        .kh-badge-lg {{
            font-size: 0.96rem;
            padding: 0.35rem 0.95rem;
        }}
        .kh-metric {{
            background-color: {PALETTE['surface']};
            border: 1px solid {PALETTE['border']};
            border-radius: 14px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 2px 8px rgba(31, 61, 46, 0.04);
        }}
        .kh-metric-label {{
            font-size: 0.78rem;
            color: {PALETTE['muted']};
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        .kh-metric-val {{
            font-size: 1.25rem;
            font-weight: 700;
            color: {PALETTE['forest']};
            margin-top: 0.15rem;
        }}
        .kh-metric-sub {{
            font-size: 0.8rem;
            color: {PALETTE['muted']};
            margin-top: 0.15rem;
        }}
        .kh-section-title {{
            font-size: 1.15rem;
            font-weight: 700;
            color: {PALETTE['forest']};
            margin: 0.85rem 0 0.25rem 0;
        }}
        .kh-section-sub {{
            font-size: 0.86rem;
            color: {PALETTE['muted']};
            margin-bottom: 0.6rem;
        }}
        .kh-notice-warm {{
            background-color: #FDF4DC;
            border: 1px solid #ECD18E;
            border-left: 5px solid {PALETTE['warning']};
            border-radius: 12px;
            padding: 0.8rem 1rem;
            color: #6B4A10;
            margin-bottom: 0.8rem;
        }}
        .kh-banner-perm {{
            background-color: #EDF5EA;
            border: 1px solid {PALETTE['sage']};
            border-left: 5px solid {PALETTE['green']};
            border-radius: 12px;
            padding: 0.7rem 1rem;
            color: {PALETTE['forest']};
            font-weight: 600;
            margin-bottom: 0.9rem;
        }}
        /* Vertical timeline */
        .kh-timeline-item {{
            position: relative;
            padding-left: 1.6rem;
            padding-bottom: 0.9rem;
            border-left: 2px solid {PALETTE['sage']};
            margin-left: 0.5rem;
        }}
        .kh-timeline-item:last-child {{
            border-left-color: transparent;
            padding-bottom: 0.2rem;
        }}
        .kh-timeline-dot {{
            position: absolute;
            left: -7px;
            top: 4px;
            width: 12px;
            height: 12px;
            border-radius: 50%;
            background-color: {PALETTE['green']};
            border: 2px solid {PALETTE['surface']};
        }}
        .kh-timeline-time {{
            font-size: 0.76rem;
            color: {PALETTE['muted']};
        }}
        .kh-timeline-body {{
            background-color: {PALETTE['surface']};
            border: 1px solid {PALETTE['border']};
            border-radius: 10px;
            padding: 0.55rem 0.85rem;
            margin-top: 0.2rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def hero_banner() -> None:
    """Render the top KnowledgeHub gradient hero banner."""
    st.markdown(
        """
        <div class="kh-hero">
            <div>
                <h1 class="kh-hero-title">🛡️ KnowledgeHub</h1>
                <p class="kh-hero-sub">Northstar Assurance, Motor Claims Resolution Assistant</p>
            </div>
            <span class="kh-hero-pill">🌿 Decision support only</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def badge(label: str, tone: str = "info", large: bool = False) -> str:
    """Return an HTML pill badge string."""
    bg, fg, border = TONE_COLORS.get(tone, TONE_COLORS["info"])
    size_cls = " kh-badge-lg" if large else ""
    return (
        f'<span class="kh-badge{size_cls}" '
        f'style="background:{bg};color:{fg};border:1px solid {border};">{esc(label)}</span>'
    )


def card(title: str, body_html: str, subtitle: str | None = None) -> None:
    """Render an ivory card with optional subtitle and HTML body."""
    sub_html = f'<div class="kh-card-sub">{esc(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="kh-card"><div class="kh-card-title">{esc(title)}</div>{sub_html}{body_html}</div>',
        unsafe_allow_html=True,
    )


def metric_card(
    label: str,
    value: str,
    sub: str | None = None,
    accent: str | None = None,
) -> None:
    """Render a compact KPI metric card with an optional coloured top border."""
    sub_html = f'<div class="kh-metric-sub">{esc(sub)}</div>' if sub else ""
    accent_color = PALETTE.get(accent, accent) if accent else None
    style = f' style="border-top: 4px solid {esc(accent_color)};"' if accent_color else ""
    st.markdown(
        f'<div class="kh-metric"{style}><div class="kh-metric-label">{esc(label)}</div>'
        f'<div class="kh-metric-val">{esc(value)}</div>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def horizontal_bar_chart(rows: list[tuple[str, int, str]]) -> None:
    """Render an ivory card with HTML/CSS horizontal bars: (label, count, palette_key_or_hex)."""
    total = sum(count for _, count, _ in rows)
    bars_html: list[str] = []
    for label, count, color_key in rows:
        color = PALETTE.get(color_key, color_key)
        pct = (count / total * 100.0) if total > 0 else 0.0
        width = max(pct, 2.0) if count > 0 else 0.0
        bars_html.append(
            f'<div style="margin-bottom:0.55rem;">'
            f'<div style="display:flex;justify-content:space-between;font-size:0.84rem;margin-bottom:0.2rem;">'
            f'<span style="font-weight:600;color:{PALETTE["forest"]};">{esc(label)}</span>'
            f'<span style="color:{PALETTE["muted"]};">{count} ({pct:.1f}%)</span>'
            f'</div>'
            f'<div style="background:#EFE8D8;border-radius:999px;height:10px;overflow:hidden;">'
            f'<div style="width:{width:.1f}%;background:{esc(color)};height:100%;border-radius:999px;"></div>'
            f'</div>'
            f'</div>'
        )
    st.markdown(
        f'<div class="kh-card">{"".join(bars_html)}</div>',
        unsafe_allow_html=True,
    )


def section_title(title: str, subtitle: str | None = None) -> None:
    """Render a styled section heading."""
    sub_html = f'<div class="kh-section-sub">{esc(subtitle)}</div>' if subtitle else ""
    st.markdown(f'<div class="kh-section-title">{esc(title)}</div>{sub_html}', unsafe_allow_html=True)


def timeline_item(time_str: str, actor: str, event: str, outcome: str) -> None:
    """Render a vertical timeline step with a green dot."""
    st.markdown(
        f"""
        <div class="kh-timeline-item">
            <span class="kh-timeline-dot"></span>
            <div class="kh-timeline-time">{esc(time_str)}</div>
            <div class="kh-timeline-body">
                <strong>{esc(actor)}</strong> — {esc(event)}
                <div style="font-size:0.84rem;color:{PALETTE['muted']};margin-top:0.15rem;">{esc(outcome)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
