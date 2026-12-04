"""Streamlit entry point for the Delivery Route Optimization Lab."""

import streamlit as st

from src.ui.explorer import explorer
from src.ui.lab import compare, playground, settings_panel
from src.ui.learn import learn
from src.ui.research import experiments_page
from src.ui.state import prepare_session

st.set_page_config(page_title="Delivery Route Optimization Lab", page_icon="📍", layout="wide",
                   initial_sidebar_state="auto")

PAGES = {
    "Route Playground": ("Delivery Route Optimization Lab",
                         "Build a delivery map, then see how local search shortens the same round trip.", playground),
    "Algorithm Explorer": ("Algorithm Explorer", "Step through recorded search decisions and see how they affect the route.", explorer),
    "Compare Algorithms": ("Compare Algorithms", "Compare returned tours, search effort and runtime from one shared start.", compare),
    "Experiments and Insights": ("Experiments and Insights", "Explore repeatable results across instance sizes and paired trials.",
                                 experiments_page),
    "Learn and About": ("Learn and About", "The problem, search rules and measurements behind the lab.", learn),
}

STYLE = """
<style>
[data-testid="stMainBlockContainer"] { max-width: 1450px; padding-top: 3.6rem;
    padding-inline: clamp(1rem, 3vw, 3.4rem); }
[data-testid="stSidebarContent"] { padding-top: 0.7rem; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: .45rem; }
.lab-brand { color: #0b7066; letter-spacing: .07em; font-weight: 750; font-size: 1.2rem; }
.lab-hero {
    border-radius: 1rem; padding: clamp(1.15rem, 2.8vw, 2.15rem) clamp(1.2rem, 3.8vw, 2.8rem);
    color: #f3fffa; background-color: #093e37;
    background-image: radial-gradient(ellipse at 99% 16%, rgba(85,184,151,.36), transparent 54%),
        linear-gradient(rgba(170,235,208,.08) 1px, transparent 1px),
        linear-gradient(90deg, rgba(170,235,208,.08) 1px, transparent 1px);
    background-size: auto, 29px 29px, 29px 29px;
}
.lab-hero h1 { color: #f3fffa; letter-spacing: -.04em; font-weight: 745; margin: 0;
    font-size: clamp(2rem, 4.1vw, 3.45rem); line-height: 1.07; padding: 0; text-wrap: balance; }
.lab-hero p { color: #dcf3e9; font-size: clamp(.95rem, 1.4vw, 1.15rem); margin: .65rem 0 0; max-width: 45rem; }
.lab-hero .course { color: #b4e1d1; font-size: .75rem; font-weight: 680; letter-spacing: .095em;
    text-transform: uppercase; margin: 0 0 .62rem; }
.lab-hero.compact { padding-block: clamp(1.05rem, 2vw, 1.5rem); }
.lab-hero.compact h1 { font-size: clamp(1.8rem, 3.6vw, 2.85rem); }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: .9rem; }
[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)
prepare_session()
with st.sidebar:
    st.markdown('<div class="lab-brand">ROUTE LAB</div>', unsafe_allow_html=True)
    page = st.radio("Navigation", tuple(PAGES), key="navigation", label_visibility="collapsed")
    if page in ("Route Playground", "Compare Algorithms"):
        settings_panel()
    else:
        st.caption("CS246/346 Artificial Intelligence · AUA")
if page != "Algorithm Explorer":
    st.session_state.playing = False
title, subtitle, render = PAGES[page]
course = '<p class="course">CS246/346 · American University of Armenia</p>' if page == "Route Playground" else ""
hero_class = "lab-hero" if course else "lab-hero compact"
st.markdown(f'<section class="{hero_class}">{course}<h1>{title}</h1><p>{subtitle}</p></section>',
            unsafe_allow_html=True)
render()
