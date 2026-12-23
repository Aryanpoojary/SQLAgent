# Self-Correcting SQL Data Analyst Agent

Ask questions about a CSV in Streamlit. Start with the included 50 synthetic sales orders or upload a UTF-8 comma-separated file with a header. Python 3.11+ is required for SQLite connection limits. Tested on Python 3.12.

## Run locally

From the extracted project directory on macOS or Linux, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
test -f .env || cp .env.example .env
python -m streamlit run app.py
```

On Windows PowerShell use `py -m venv .venv`, `.\.venv\Scripts\Activate.ps1` and `if (!(Test-Path .env)) { Copy-Item .env.example .env }` for the corresponding steps.

Open the local URL printed by Streamlit. The private build automatically reads the bundled .env. Never distribute the private build. For a source-only installation the server owner sets NVIDIA_API_KEY in .env once and restarts. Users never enter credentials. Restrict access since all users consume the owner’s quota. Keep .env private. The OpenAI SDK calls only https://integrate.api.nvidia.com/v1. The default is `nvidia/nemotron-3.5-lightning-30b-a3b`. If unavailable, enter an accessible NVIDIA chat model ID in the sidebar.

Try “Show total sales by region, highest first” for a bar chart, “Show total sales by date” for a line chart or “List units sold and total sales for each order” for a scatter plot. Open SQL history to inspect each attempt.

## How it works

1. **app.py** reads the selected file on each run. **db_utils.py** uses Pandas type inference, normalizes headers and resolves name collisions. Check the preview for inferred types and renamed fields. Leading zeros in numeric identifiers can be lost.
2. Pandas writes one table named `data` to a fresh in-memory SQLite connection. PRAGMA table_info and SELECT with LIMIT 3 supply the schema and examples.
3. **agent.py** requests one query. SQLite runs it in query-only mode with an authorizer restricting operations and table access. A progress callback interrupts long queries after roughly five seconds. Results over 5,000 rows trigger a correction request.
4. On sqlite3.Error the loop appends the executed SQL as an assistant message and the exact error in a user message. It stops at the first successful execution or after three total attempts. A valid query can still answer the wrong question. Review the SQL before relying on the answer.
5. A separate call requests a two-to-four sentence summary. The UI shows the result and adds a Plotly chart for suitable two-column outputs. The database closes after each run.

Only use data you are authorized to share. NVIDIA receives the question, schema, up to three sample rows, SQL and errors during repairs, and up to 40 result rows for summarization. Large or wide inputs may exceed memory or model context limits. The execution controls are intended for a local demo and do not provide full resource isolation.

## Evaluation

```bash
python -m unittest -v
python eval_script.py
```

The first command runs offline tests with simulated model responses, real SQLite and Streamlit's test runner. The second needs an environment or .env key and makes 6–18 live generation calls. Use `python eval_script.py --model MODEL_ID` to override the default.

Each of six questions uses the same first query for both scores. The benchmark compares the first and final result with independent Pandas calculations, ignoring row order and column names while preserving column order and duplicates. Numbers are rounded to two decimal places. Failed SQL counts as incorrect. API failures stop the run. Summaries are excluded. Equal scores are possible when the first queries execute without errors.
