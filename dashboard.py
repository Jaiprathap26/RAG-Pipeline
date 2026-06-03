import streamlit as st
import pandas as pd
import json

# Set up page configuration
st.set_page_config(page_title="RAG Evaluation Dashboard", layout="wide")

st.title("RAG Evaluation Dashboard")
st.markdown("Side-by-side comparison of fixed-size and semantic chunking strategies.")

# In a real app, this data would be dynamically generated or loaded from a database/file
# Here we mock the data to show the layout, or attempt to load from a file if it exists.
try:
    with open("eval_results.json", "r") as f:
        results = json.load(f)
except FileNotFoundError:
    # Mock data for demonstration purposes
    results = {
        "fixed": {
            "context_recall": 0.85,
            "faithfulness": 0.90,
            "sample_q": "What is the main topic?",
            "sample_a": "The main topic is cloud computing.",
            "sample_c": ["Cloud computing is...", "...in the cloud."]
        },
        "semantic": {
            "context_recall": 0.92,
            "faithfulness": 0.95,
            "sample_q": "What is the main topic?",
            "sample_a": "The main topic is cloud computing architecture.",
            "sample_c": ["Cloud computing architecture involves..."]
        }
    }

st.header("Metrics Comparison")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Fixed-Size Chunking")
    st.metric(label="Context Recall", value=f"{results['fixed']['context_recall']:.2f}")
    st.metric(label="Faithfulness", value=f"{results['fixed']['faithfulness']:.2f}")

with col2:
    st.subheader("Semantic Chunking")
    st.metric(label="Context Recall", value=f"{results['semantic']['context_recall']:.2f}")
    st.metric(label="Faithfulness", value=f"{results['semantic']['faithfulness']:.2f}")

st.header("Sample Results Comparison")

col3, col4 = st.columns(2)

with col3:
    st.markdown("**Fixed-Size Chunking**")
    st.write(f"**Q:** {results['fixed']['sample_q']}")
    st.write(f"**A:** {results['fixed']['sample_a']}")
    with st.expander("View Contexts"):
        for i, ctx in enumerate(results['fixed']['sample_c']):
            st.info(f"Context {i+1}: {ctx}")

with col4:
    st.markdown("**Semantic Chunking**")
    st.write(f"**Q:** {results['semantic']['sample_q']}")
    st.write(f"**A:** {results['semantic']['sample_a']}")
    with st.expander("View Contexts"):
        for i, ctx in enumerate(results['semantic']['sample_c']):
            st.info(f"Context {i+1}: {ctx}")

st.sidebar.header("Configuration")
st.sidebar.info("This dashboard compares different chunking strategies for the RAG pipeline.")
