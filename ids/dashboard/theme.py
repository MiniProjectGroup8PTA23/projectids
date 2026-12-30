"""Colours and CSS for the dark SOC theme."""
import streamlit as st

SURFACE = '#191919'
TEXT = '#efefef'
MUTED = '#9c9c9c'
GRID = 'rgba(255,255,255,0.08)'
# Series colours, validated for colour-blind separation on the dark surface.
BLUE, ORANGE, AQUA = '#338ced', '#e76624', '#00a888'
# Status colours, always shown with an icon and a word.
STATUS = {'normal': '#0aac23', 'suspicious': '#d28e05', 'attack': '#eb6263',
          'idle': MUTED}
SEQUENTIAL = [[0.0, SURFACE], [0.25, '#0e3d7e'], [0.6, '#2370cd'],
              [1.0, '#9dc8f7']]

CSS = f"""
<style>
.block-container {{ padding-top: 3.2rem; }}
[data-testid="stMetric"] {{
  background: {SURFACE}; border: 1px solid #2c3440; border-radius: 8px;
  padding: 10px 14px;
}}
.soc-banner {{
  border: 1px solid; border-left-width: 6px; border-radius: 8px;
  padding: 14px 18px; margin: 6px 0 14px;
}}
.soc-banner .title {{ font-size: 1.15rem; font-weight: 700; color: {TEXT}; }}
.soc-banner .sub {{ color: {MUTED}; font-size: 0.9rem; margin-top: 2px; }}
.soc-chip {{
  display: inline-block; border: 1px solid #2c3440; border-radius: 999px;
  padding: 2px 10px; margin-right: 6px; font-size: 0.8rem; color: {TEXT};
}}
.soc-card {{
  background: {SURFACE}; border: 1px solid #2c3440; border-radius: 8px;
  padding: 12px 16px; min-height: 150px;
}}
.soc-card .state {{ font-size: 1.3rem; font-weight: 700; margin: 4px 0; }}
.soc-card .sub {{ color: {MUTED}; font-size: 0.85rem; }}
</style>
"""


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
