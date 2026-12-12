# Dataset Explorer (`df-visualizer`)

Lightweight local tabular dataset profiler and interactive browser dashboard. Inspect dataset shape, missingness, distributions, correlations, data-quality checks, and virtualized row previews with one command, then export HTML, JSON, or CSV reports.

## Option 1: Install via `pip`

```bash
pip install df-visualizer
```

To enable Parquet/Feather (`.parquet`, `.pq`, `.feather`, `.arrow`) and Excel (`.xlsx`) support:

```bash
pip install "df-visualizer[all]"
```

Run from anywhere:

```bash
df-visualize path/to/data.csv
```

*(Alias: `df-visualizer path/to/data.csv`)*

## Option 2: Run by Cloning the Repository

```bash
git clone https://github.com/Nodal-leaf/Dataset-Summarizer.git
cd Dataset-Summarizer
```

With [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync                  # or: uv sync --extra all
uv run python df_visualize.py path/to/data.csv
```

Or with `pip` in a virtual environment:

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux:        source .venv/bin/activate
pip install -e .         # or: pip install -e ".[all]"
df-visualize path/to/data.csv
```

*(You can also run the local launcher directly after installing dependencies: `python df_visualize.py path/to/data.csv`.)*

## Common Options

- `--host 127.0.0.1` — bind host (default: `127.0.0.1`)
- `--port 8765` — local server port (auto-picks a free port if omitted and 8765 is busy; use `0` for automatic)
- `--no-browser` — start the server without opening a browser tab
- `--delimiter ","` — override delimiter for CSV/TSV files
- `--encoding utf-8` — override text encoding
- `--sheet Sheet1` — select a worksheet for Excel files
- `--max-rows 50000` — limit rows loaded from large files
- `--debug` — show full Python tracebacks on unexpected errors

## Supported Formats

- CSV (`.csv`), TSV (`.tsv`)
- JSON records & JSON Lines (`.json`, `.jsonl`, `.ndjson`)
- Parquet (`.parquet`, `.pq`) with `pyarrow`
- Feather / Arrow (`.feather`, `.arrow`) with `pyarrow`
- Excel (`.xlsx`, `.xls`) with `openpyxl` / `xlrd`
