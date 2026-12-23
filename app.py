import os
import sqlite3
from contextlib import closing

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAIError

from agent import DEFAULT_MODEL, make_client, solve, summarize
from db_utils import SAMPLE, load_csv, prepare


def chart(frame):
    if frame.shape[1] != 2 or len(frame) < 2:
        return
    numbers = list(frame.select_dtypes(include="number"))
    if len(numbers) == 2:
        return px.scatter(frame, x=numbers[0], y=numbers[1])
    if len(numbers) == 1:
        y = numbers[0]
        x = next(c for c in frame if c != y)
        if frame[x].astype(str).str.fullmatch(r"\d{4}-\d{2}(-\d{2})?").all():
            return px.line(frame.sort_values(x), x=x, y=y, markers=True)
        if len(frame) <= 50 and frame[x].is_unique:
            return px.bar(frame, x=x, y=y)


load_dotenv()
st.set_page_config(page_title="SQL Data Analyst", layout="wide")
with st.sidebar:
    st.header("Data source")
    upload = st.file_uploader("Upload a CSV", type="csv")
    if upload is None:
        st.caption("Using the 50-order sales sample")
    st.divider()
    st.header("NVIDIA API")
    key = os.getenv("NVIDIA_API_KEY", "").strip()
    model = st.text_input("Model", DEFAULT_MODEL).strip()
    st.caption("Submitting sends your question, schema, up to 3 sample rows, SQL, errors and up to 40 result rows to NVIDIA.")

st.title("Self-Correcting SQL Data Analyst Agent")
try:
    frame = load_csv(upload or SAMPLE)
    connection, schema = prepare(frame)
except (ValueError, sqlite3.Error, pd.errors.DatabaseError, OverflowError) as exc:
    st.error(f"Could not import this CSV. Check UTF-8 encoding and column counts. {exc}")
    st.stop()

with closing(connection):
    st.caption(f"{upload.name if upload else SAMPLE.name}  ·  {len(frame):,} rows  ·  {len(frame.columns)} columns")
    with st.expander("Preview data and SQLite schema"):
        st.dataframe(frame.head(10), hide_index=True)
        st.json(schema)
    with st.form("analysis"):
        question = st.text_input("Ask a question", placeholder="Which region generated the most sales?").strip()
        submit = st.form_submit_button("Analyze", type="primary")
    if submit:
        if not key:
            st.error("The server is missing its NVIDIA configuration. Contact the administrator.")
            st.stop()
        if not (model and question):
            st.warning("Enter a model and question.")
            st.stop()
        client = make_client(key.strip())
        try:
            with st.spinner("Generating and checking SQL…"):
                attempts = solve(client, model, connection, schema, question)
            last = attempts[-1]
            with st.expander(f"SQL history · {len(attempts)} of 3 attempts", expanded=len(attempts) > 1):
                for i, attempt in enumerate(attempts, 1):
                    st.write(f"Attempt {i}")
                    if attempt.sql:
                        st.code(attempt.sql, language="sql")
                    if attempt.error:
                        st.error(attempt.error)
            if last.result is None:
                st.error("No result after three attempts. Check the history above. For empty responses, retry or change the NVIDIA model.")
                st.stop()
            answer = st.empty()
            st.dataframe(last.result, hide_index=True)
            figure = chart(last.result)
            if figure is not None:
                with st.expander("Chart", expanded=True):
                    st.plotly_chart(figure)
            with st.spinner("Summarizing results…"):
                answer.text(summarize(client, model, question, last) or "No summary returned.")
        except OpenAIError as exc:
            st.error(f"NVIDIA request failed ({type(exc).__name__}). Check model availability or contact the administrator.")
