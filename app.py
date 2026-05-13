import sys
from pathlib import Path

# Ensure project root is in sys.path regardless of launch directory
sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st

st.set_page_config(
    page_title="RAG Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

indexing_page = st.Page("pages/1_Indexation.py", title="Indexation", icon="📑")
assistant_page = st.Page("pages/2_Assistant.py", title="Assistant IA", icon="💬")

pg = st.navigation([indexing_page, assistant_page])
pg.run()
