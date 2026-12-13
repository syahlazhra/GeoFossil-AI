from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="GeoFossil AI",
    page_icon=":material/science:",
    layout="wide",
)

pages = [
    st.Page("pages/beranda.py", title="Beranda", icon=":material/home:", default=True),
    st.Page("pages/analisis.py", title="Analisis Fosil", icon=":material/biotech:"),
]

current_page = st.navigation(pages, position="hidden")

st.html(Path(__file__).resolve().parent / "assets" / "style.css")

with st.container(
    horizontal=True,
    horizontal_alignment="center",
    gap="medium",
    key="top_nav_header",
):
    for page in pages:
        st.page_link(page, label=page.title, icon=page.icon)

current_page.run()
