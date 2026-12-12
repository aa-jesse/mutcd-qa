"""Streamlit app: ask a MUTCD question, see the top sections with paragraph citations.

Run:  streamlit run app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from mutcd_qa.answer import generate_answer  # noqa: E402
from mutcd_qa.retrieve import Retriever  # noqa: E402

TYPE_COLOR = {"Standard": "red", "Guidance": "orange", "Option": "blue", "Support": "gray"}

st.set_page_config(page_title="MUTCD Q&A", layout="wide")
st.title("MUTCD 11th Edition Q&A")
st.caption("Retrieval over the MUTCD 11th Edition with Revision 1. Always confirm against the official Manual.")

mode = st.sidebar.selectbox("Retrieval mode", ["hybrid", "bm25", "dense"], index=0)
k = st.sidebar.slider("Sections to show", 1, 10, 5)


@st.cache_resource
def load(mode: str) -> Retriever:
    return Retriever("data/chunks.jsonl", mode=mode)


try:
    retriever = load(mode)
except Exception as e:  # dense model unavailable, for example offline
    st.sidebar.warning(f"{mode} mode failed ({e}). Falling back to bm25.")
    retriever = load("bm25")

q = st.text_input("Question", placeholder="When are countdown pedestrian signals required?")
if q:
    sections = retriever.search_sections(q, k=k)
    answer = generate_answer(q, sections)
    if answer:
        st.subheader("Answer")
        st.markdown(answer)
    st.subheader("Matching sections")
    for s in sections:
        with st.expander(f"Section {s['section']}: {s['title']}", expanded=s is sections[0]):
            for c in s["chunks"]:
                color = TYPE_COLOR.get(c["type"], "gray")
                st.markdown(f":{color}[**{c['type']}**] · Paragraph {int(c['para'])} · page {c['page']}")
                st.write(c["text"])
