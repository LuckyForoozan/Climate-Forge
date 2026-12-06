import os, glob
import streamlit as st
import pymupdf as fitz
from forge.knowledge import KnowledgeIndex
from forge.pipeline import Pipeline
from forge.baseline import BaselinePipeline
from forge.llm import llm


def load_index(folder="data", size=200, overlap=40):
    idx = KnowledgeIndex()
    for pdf in glob.glob(f"{folder}/*.pdf"):
        for page_no, page in enumerate(fitz.open(pdf), 1):
            words = page.get_text().split()
            for i in range(0, len(words), size - overlap):
                chunk = " ".join(words[i:i + size])
                if chunk:
                    idx.add(chunk, source=os.path.basename(pdf), page=page_no)
    idx.build()
    return idx


@st.cache_resource
def get_pipes():
    idx = load_index()
    return BaselinePipeline(llm, idx, k=2), Pipeline(llm, idx)  


st.set_page_config(page_title="Climate Forge", layout="wide")
st.title("Climate Forge")
st.caption("Baseline vs multi-agent context pipeline on IPCC AR6 WG1")

q = st.text_input("Ask a climate question", "What is the best estimate of equilibrium climate sensitivity in AR6?")

if st.button("Run") and q:
    baseline, forge = get_pipes()
    c1, c2 = st.columns(2)
    for col, name, pipe in [(c1, "Baseline", baseline), (c2, "Climate Forge", forge)]:
        with col:
            st.subheader(name)
            with st.spinner("Running..."):
                r = pipe.run(f"demo_{name}", q)
            st.write(r["answer"])
            st.caption(f"Tokens: {r['tokens']} | Route: {r['route']['mode']} | Alerts: {r['alerts']}")

st.divider()
st.subheader("Results (gpt-oss-120b, K=2)")
st.table({
    "Benchmark": ["Core (12 tasks)", "ClimaQA (50 questions)"],
    "Baseline accuracy": [0.33, 0.46],
    "Climate Forge accuracy": [0.42, 0.86],
    "Baseline tokens": [678, 604],
    "Climate Forge tokens": [2517, 2915],
})