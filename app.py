import __main__

import streamlit as st

from showroom_app.components.navigation import render_sidebar
from showroom_app.config import CUSTOM_CSS
from showroom_app.utils.artifacts import ScratchLinearRegression
from showroom_app.pages import (
    about,
    arabic_sentiment,
    dashboard,
    flower_classification,
    spam_detection,
    vehicle_estimation,
)

# Legacy joblib artifacts refer to this class through __main__.
setattr(__main__, "ScratchLinearRegression", ScratchLinearRegression)

st.set_page_config(
    page_title="Showroom Intelligence | Estimation automobile",
    page_icon="\U0001f699",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

if "active_page" not in st.session_state:
    st.session_state.active_page = "Dashboard"

page = render_sidebar()
page_renderers = {
    "Dashboard": dashboard.render,
    "Flower Classification": flower_classification.render,
    "Car Price Prediction": vehicle_estimation.render,
    "Spam Detection": spam_detection.render,
    "Arabic Sentiment Analysis": arabic_sentiment.render,
    "About": about.render,
}
page_renderers.get(page, dashboard.render)()
