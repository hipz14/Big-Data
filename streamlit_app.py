import streamlit as st

from streamlit_viz.copy import (
    APP_TITLE,
    NAV_EXPLAIN,
    NAV_PREDICT,
    NAV_QUALITY,
    NAV_SCENARIO,
)
from streamlit_viz.layout import render_artifact_sidebar, setup_app

st.set_page_config(
    page_title=APP_TITLE,
    layout="wide",
    initial_sidebar_state="expanded",
)

setup_app()
render_artifact_sidebar()

predict_page = st.Page("pages/1_du_doan.py", title=NAV_PREDICT, default=True)
scenario_page = st.Page("pages/2_phan_tich_kich_ban.py", title=NAV_SCENARIO)
explain_page = st.Page("pages/3_giai_thich.py", title=NAV_EXPLAIN)
quality_page = st.Page("pages/4_chat_luong_model.py", title=NAV_QUALITY)

pg = st.navigation([predict_page, scenario_page, explain_page, quality_page])
pg.run()
