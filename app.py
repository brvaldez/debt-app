"""Entry point: streamlit run app.py"""

from pathlib import Path

import streamlit as st

from debtapp import data, ui
from debtapp.theme import register_template

st.set_page_config(page_title="Household Debt", page_icon=":material/account_balance:", layout="wide")
register_template()
ui.inject_css()
st.logo(str(Path(__file__).parent / "assets" / "logo.svg"), size="large")

pages = {
    "Overview": [
        st.Page("views/home.py", title="Home", icon=":material/home:", default=True),
    ],
    "The analysis": [
        st.Page("views/national_trends.py", title="1. National trends", icon=":material/trending_up:"),
        st.Page("views/falling_behind.py", title="2. Falling behind", icon=":material/warning:"),
        st.Page("views/what_drives.py", title="3. What drives it", icon=":material/insights:"),
        st.Page("views/state_profiles.py", title="4. State profiles", icon=":material/map:"),
    ],
    "Your turn": [
        st.Page("views/where_you_stand.py", title="Where do you stand?", icon=":material/person_search:"),
    ],
}
nav = st.navigation(pages)
ui.sidebar_extras(data.data_as_of())
nav.run()
