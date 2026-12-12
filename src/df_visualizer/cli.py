"""CLI entry point for Dataset Explorer: df-visualize [DATASET_PATH]."""

from __future__ import annotations

import argparse
import importlib.util
import sys
import threading
import traceback
import webbrowser
from pathlib import Path

from df_visualizer.loader import SUPPORTED_FORMATS, LoadError, detect_format
from df_visualizer.server import AppState, create_server, suggest_free_port

DEFAULT_PORT = 8765

USAGE_EXAMPLES = """Examples:
  df-visualize data.csv
  df-visualize sales.xlsx --sheet Orders --port 8080
  df-visualize logs.jsonl --no-browser --max-rows 50000"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="df-visualize",
        description="Inspect and profile a local tabular dataset in an interactive browser dashboard.",
        epilog=USAGE_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("dataset_path", nargs="?", help="Path to a supported dataset file (.csv, .tsv, .parquet, .xlsx, .json, .jsonl, .feather).")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=None, help=f"Local server port (default: {DEFAULT_PORT}; use 0 for automatic).")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the browser.")
    parser.add_argument("--delimiter", default=None, help="Override delimiter for CSV/TSV files.")
    parser.add_argument("--encoding", default=None, help="Override text encoding (e.g. utf-8, cp1252).")
    parser.add_argument("--sheet", default=None, help="Worksheet name for Excel workbooks.")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional maximum number of rows to load.")
    parser.add_argument("--debug", action="store_true", help="Show full Python tracebacks on unexpected errors.")
    return parser


def _prompt_interactive_file() -> str | None:
    """Offer a lightweight terminal file picker when running interactively."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return None
    candidates = sorted(
        p for p in Path.cwd().iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_FORMATS
    )[:20]
    if not candidates:
        return None

    print("Supported dataset files in current directory:")
    for idx, p in enumerate(candidates, 1):
        print(f"  {idx}. {p.name}")
    try:
        choice = input("Choose a number or enter a file path (Enter to cancel): ").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    if not choice:
        return None
    if choice.isdigit():
        num = int(choice)
        if 1 <= num <= len(candidates):
            return str(candidates[num - 1])
    return choice


def preflight_check(raw_path: str) -> tuple[Path, str]:
    """Fail fast on missing, unsupported, unreadable, empty, or dependency-blocked files."""
    path = Path(raw_path).expanduser()
    try:
        resolved = path.resolve()
    except OSError as exc:
        raise LoadError("Invalid file path.", "Check the path syntax.", "invalid_path", str(exc)) from exc

    if not resolved.exists():
        raise LoadError(f"File not found: {resolved}", "Check the path and try again.", "not_found")
    if not resolved.is_file():
        raise LoadError(f"Path is not a file: {resolved}", "Provide a file path, not a directory.", "not_a_file")

    fmt = detect_format(resolved)

    try:
        size = resolved.stat().st_size
        with resolved.open("rb"):
            pass
    except PermissionError as exc:
        raise LoadError(
            f"Permission denied reading '{resolved.name}'.",
            "Check file read permissions and try again.",
            "permission_denied",
        ) from exc
    except OSError as exc:
        raise LoadError(f"Cannot read '{resolved.name}'.", str(exc), "io_error") from exc

    if size == 0:
        raise LoadError(
            f"File '{resolved.name}' is empty (0 bytes).",
            "Provide a non-empty dataset file.",
            "empty_file",
        )

    ext = resolved.suffix.lower()
    if fmt in ("parquet", "feather") and importlib.util.find_spec("pyarrow") is None:
        raise LoadError(
            f"Missing optional dependency 'pyarrow' for {fmt} files.",
            "Install it with: uv add pyarrow (or pip install pyarrow).",
            "missing_dependency",
        )
    if ext == ".xlsx" and importlib.util.find_spec("openpyxl") is None:
        raise LoadError(
            "Missing optional dependency 'openpyxl' for .xlsx files.",
            "Install it with: uv add openpyxl (or pip install openpyxl).",
            "missing_dependency",
        )
    if ext == ".xls" and importlib.util.find_spec("xlrd") is None:
        raise LoadError(
            "Missing optional dependency 'xlrd' for legacy .xls files.",
            "Install it with: uv add xlrd (or pip install xlrd).",
            "missing_dependency",
        )

    return resolved, fmt


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    dataset_arg = args.dataset_path
    if not dataset_arg:
        dataset_arg = _prompt_interactive_file()
        if not dataset_arg:
            parser.print_help()
            return 2

    try:
        resolved, fmt = preflight_check(dataset_arg)
    except LoadError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        if args.debug:
            traceback.print_exc()
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1

    opts = {
        "delimiter": args.delimiter,
        "encoding": args.encoding,
        "sheet": args.sheet,
        "max_rows": args.max_rows,
    }
    state = AppState(resolved, opts)

    requested_port = DEFAULT_PORT if args.port is None else args.port
    try:
        httpd = create_server(args.host, requested_port, state)
    except OSError as exc:
        if args.port is None:
            httpd = create_server(args.host, 0, state)
            print(f"Note: Port {DEFAULT_PORT} is already in use; using port {httpd.server_address[1]} instead.")
        else:
            suggested = suggest_free_port(args.host)
            print(
                f"Error: Port {args.port} on {args.host} is unavailable ({exc.strerror or exc}).\n"
                f"Retry with an available port: df-visualize \"{resolved}\" --port {suggested}",
                file=sys.stderr,
            )
            return 1

    actual_port = httpd.server_address[1]
    url = f"http://{args.host}:{actual_port}/"

    print(f"File:   {resolved}")
    print(f"Format: {fmt}")
    print(f"URL:    {url}")
    print("Status: Starting background loader & profiler (press Ctrl+C to stop)...")

    state.start_background_load()
    if not args.no_browser:
        threading.Timer(0.15, webbrowser.open, args=(url,)).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Dataset Explorer.")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
