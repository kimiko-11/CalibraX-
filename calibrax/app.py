"""CalibraX Streamlit multipage entrypoint."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

APP_DIRECTORY = Path(__file__).resolve().parent

st.set_page_config(
    page_title="CalibraX | LiDAR ↔ Camera",
    page_icon="⌖",
    layout="wide",
    initial_sidebar_state="expanded",
)

navigation = st.navigation(
    [
        st.Page(
            APP_DIRECTORY / "simulator.py",
            title="Calibration Simulator",
            icon=":material/tune:",
            default=True,
        ),
        st.Page(
            APP_DIRECTORY / "pages" / "1_Learn_the_Basics.py",
            title="Learn the Basics",
            icon=":material/school:",
        ),
    ]
)
navigation.run()
