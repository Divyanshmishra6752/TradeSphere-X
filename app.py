from pathlib import Path

import streamlit as st

from views import overview
from views.sections import PLANS, planned

st.set_page_config(page_title="TradeSphere X", page_icon="📈", layout="wide")
css = Path(__file__).parent / "assets" / "styles.css"
st.markdown(f"<style>{css.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
st.sidebar.header("TradeSphere X")
st.sidebar.caption("Financial intelligence and portfolio risk management")

pages = [st.Page(overview.render, title="Overview", url_path="overview", default=True)]
pages += [st.Page(planned(n), title=n, url_path=n.lower().replace(" ", "-")) for n in PLANS]
st.navigation(pages).run()
