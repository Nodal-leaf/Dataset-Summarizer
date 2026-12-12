"""Lightweight threaded HTTP server and background profiling state."""

from __future__ import annotations

import importlib.resources
import json
import socket
import sys
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from df_visualizer.exporter import generate_report
from df_visualizer.loader import LoadError, LoadedDataset, load_dataset
from df_visualizer.profiler import compute_relationships, compute_scatter, profile_dataset, query_preview


def _load_ui_bytes() -> bytes:
    return importlib.resources.files("df_visualizer").joinpath("ui.html").read_bytes()


class AppState:
    """Thread-safe session state for staged background loading and cached analysis."""

    def __init__(self, path: Path, load_opts: dict[str, Any]) -> None:
        self.path = path
        self.load_opts = dict(load_opts)
        self.lock = threading.Lock()
        self.stage = "Opening file"
        self.stage_index = 0
        self.status_message = f"Opening {path.name}…"
        self.ready = False
        self.error: dict[str, Any] | None = None
        self.loaded: LoadedDataset | None = None
        self.profile: dict[str, Any] | None = None
        self.rel_cache: dict[tuple[Any, ...], dict[str, Any]] = {}

    def start_background_load(self, new_opts: dict[str, Any] | None = None) -> None:
        with self.lock:
            if new_opts is not None:
                self.load_opts.update(new_opts)
            self.stage = "Opening file"
            self.stage_index = 0
            self.status_message = f"Opening {self.path.name}…"
            self.ready = False
            self.error = None
            self.loaded = None
            self.profile = None
            self.rel_cache.clear()
            opts = dict(self.load_opts)

        thread = threading.Thread(target=self._run_worker, args=(opts,), daemon=True)
        thread.start()

    def _set_stage(self, index: int, stage: str, msg: str) -> None:
        with self.lock:
            self.stage_index = index
            self.stage = stage
            self.status_message = msg

    def _run_worker(self, opts: dict[str, Any]) -> None:
        try:
            self._set_stage(1, "Reading rows", f"Reading rows from {self.path.name}…")
            loaded = load_dataset(
                self.path,
                delimiter=opts.get("delimiter"),
                encoding=opts.get("encoding"),
                sheet=opts.get("sheet"),
                max_rows=opts.get("max_rows"),
            )
            self._set_stage(2, "Profiling columns", f"Profiling {len(loaded.df.columns)} columns across {len(loaded.df):,} rows…")
            prof = profile_dataset(loaded)

            self._set_stage(3, "Preparing dashboard", "Preparing dashboard summaries…")
            with self.lock:
                self.loaded = loaded
                self.profile = prof
                self.ready = True
                self.stage = "Ready"
                self.stage_index = 4
                self.status_message = f"Loaded {loaded.df.shape[0]:,} rows × {loaded.df.shape[1]} columns."
        except LoadError as exc:
            with self.lock:
                self.error = {
                    "message": exc.message,
                    "hint": exc.hint,
                    "code": exc.code,
                    "detail": exc.detail,
                    "recovery": exc.recovery,
                }
                self.stage = "Error"
                self.status_message = exc.message
        except Exception as exc:  # pragma: no cover - safety net for unexpected pandas issues
            with self.lock:
                self.error = {
                    "message": "Unexpected error while profiling dataset.",
                    "hint": "Try limiting rows or checking the input file format.",
                    "code": "internal_error",
                    "detail": str(exc),
                    "recovery": {"allow_row_limit": True},
                }
                self.stage = "Error"
                self.status_message = "Unexpected profiling error."

    def snapshot_status(self) -> dict[str, Any]:
        with self.lock:
            return {
                "filename": self.path.name,
                "path": str(self.path),
                "stage": self.stage,
                "stage_index": self.stage_index,
                "stages": ["Opening file", "Reading rows", "Profiling columns", "Preparing dashboard"],
                "message": self.status_message,
                "ready": self.ready,
                "error": self.error,
                "options": self.load_opts,
            }

    def get_loaded(self) -> tuple[LoadedDataset, dict[str, Any]]:
        with self.lock:
            if not self.ready or self.loaded is None or self.profile is None:
                raise RuntimeError("Dataset is not ready yet.")
            return self.loaded, self.profile

    def get_relationships(
        self,
        method: str,
        num_col: str | None,
        cat_col: str | None,
        cat_a: str | None,
        cat_b: str | None,
    ) -> dict[str, Any]:
        key = (method, num_col, cat_col, cat_a, cat_b)
        with self.lock:
            if key in self.rel_cache:
                return self.rel_cache[key]
            if not self.ready or self.loaded is None or self.profile is None:
                raise RuntimeError("Dataset is not ready yet.")
            df = self.loaded.df
            cols = self.profile["columns"]

        result = compute_relationships(
            df,
            cols,
            method=method,
            num_col=num_col,
            cat_col=cat_col,
            cat_a=cat_a,
            cat_b=cat_b,
        )
        with self.lock:
            if self.ready:
                self.rel_cache[key] = result
        return result


def suggest_free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _make_handler(state: AppState) -> type[BaseHTTPRequestHandler]:
    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # Keep terminal output quiet after startup.

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, status: int, data: bytes, content_type: str, filename: str | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            if filename:
                safe_name = filename.replace('"', "")
                self.send_header("Content-Disposition", f'attachment; filename="{safe_name}"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(min(length, 1_000_000))
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)

            if parsed.path == "/":
                self._send_bytes(HTTPStatus.OK, _load_ui_bytes(), "text/html; charset=utf-8")
                return

            if parsed.path == "/api/status":
                self._send_json(HTTPStatus.OK, state.snapshot_status())
                return

            try:
                loaded, profile = state.get_loaded()
            except RuntimeError as exc:
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
                return

            if parsed.path == "/api/profile":
                self._send_json(HTTPStatus.OK, profile)
                return

            if parsed.path == "/api/relationships":
                data = state.get_relationships(
                    method=qs.get("method", ["pearson"])[0],
                    num_col=qs.get("num_col", [None])[0],
                    cat_col=qs.get("cat_col", [None])[0],
                    cat_a=qs.get("cat_a", [None])[0],
                    cat_b=qs.get("cat_b", [None])[0],
                )
                self._send_json(HTTPStatus.OK, data)
                return

            if parsed.path == "/api/scatter":
                x_col = qs.get("x", [""])[0]
                y_col = qs.get("y", [""])[0]
                try:
                    data = compute_scatter(loaded.df, x_col, y_col)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, data)
                return

            if parsed.path == "/api/preview":
                try:
                    page = int(qs.get("page", ["1"])[0])
                    page_size = int(qs.get("page_size", ["50"])[0])
                    sort_col = qs.get("sort_col", [None])[0] or None
                    sort_dir = qs.get("sort_dir", ["asc"])[0]
                    filters = json.loads(qs.get("filters", ["[]"])[0])
                    special_raw = qs.get("special", ["null"])[0]
                    special = json.loads(special_raw) if special_raw else None
                    cols_raw = qs.get("cols", ["null"])[0]
                    cols = json.loads(cols_raw) if cols_raw else None
                except (ValueError, json.JSONDecodeError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid query parameter: {exc}"})
                    return

                data = query_preview(
                    loaded.df,
                    page=page,
                    page_size=page_size,
                    sort_col=sort_col,
                    sort_dir=sort_dir,
                    filters=filters,
                    special=special,
                    cols=cols,
                )
                self._send_json(HTTPStatus.OK, data)
                return

            if parsed.path == "/api/export":
                fmt = qs.get("format", ["html"])[0]
                include_rows = qs.get("include_rows", ["0"])[0] in ("1", "true", "yes")
                try:
                    data, content_type, filename = generate_report(
                        fmt, profile, df=loaded.df, include_rows=include_rows
                    )
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_bytes(HTTPStatus.OK, data, content_type, filename=filename)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint."})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/api/reload":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint."})
                return
            try:
                body = self._read_json_body()
            except json.JSONDecodeError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body."})
                return

            opts: dict[str, Any] = {}
            if "delimiter" in body:
                opts["delimiter"] = body["delimiter"] or None
            if "encoding" in body:
                opts["encoding"] = body["encoding"] or None
            if "sheet" in body:
                opts["sheet"] = body["sheet"] or None
            if "max_rows" in body:
                raw_mr = body["max_rows"]
                try:
                    opts["max_rows"] = int(raw_mr) if raw_mr not in (None, "", 0) else None
                except (TypeError, ValueError):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "max_rows must be an integer."})
                    return

            state.start_background_load(opts)
            self._send_json(HTTPStatus.ACCEPTED, state.snapshot_status())

    return DashboardHandler


class _LocalHTTPServer(ThreadingHTTPServer):
    # On Windows, SO_REUSEADDR lets two active processes bind the same port simultaneously.
    allow_reuse_address = sys.platform != "win32"
    daemon_threads = True


def create_server(host: str, port: int, state: AppState) -> ThreadingHTTPServer:
    """Bind the local ThreadingHTTPServer or raise OSError if port is unavailable."""
    return _LocalHTTPServer((host, port), _make_handler(state))
