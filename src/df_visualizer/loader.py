"""Safe, read-only tabular dataset loader with format detection and recovery metadata."""

from __future__ import annotations

import csv
import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

SUPPORTED_FORMATS: dict[str, str] = {
    ".csv": "csv",
    ".tsv": "tsv",
    ".parquet": "parquet",
    ".pq": "parquet",
    ".xlsx": "excel",
    ".xls": "excel",
    ".json": "json",
    ".jsonl": "jsonl",
    ".ndjson": "jsonl",
    ".feather": "feather",
    ".arrow": "feather",
}

DEFAULT_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")


@dataclass
class LoadError(Exception):
    """Actionable load failure without exposing raw tracebacks."""

    message: str
    hint: str
    code: str = "load_error"
    detail: str = ""
    recovery: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"{self.message} {self.hint}".strip()


@dataclass
class LoadedDataset:
    """Loaded DataFrame together with source provenance and parse metadata."""

    df: pd.DataFrame
    path: Path
    format_name: str
    file_size_bytes: int
    encoding: str | None = None
    delimiter: str | None = None
    sheet_name: str | None = None
    available_sheets: list[str] = field(default_factory=list)
    is_row_limited: bool = False
    row_limit: int | None = None
    warnings: list[str] = field(default_factory=list)


def detect_format(path: Path) -> str:
    """Identify dataset format strictly from its file extension."""
    ext = path.suffix.lower()
    if ext not in SUPPORTED_FORMATS:
        supported = ", ".join(sorted(SUPPORTED_FORMATS))
        raise LoadError(
            message=f"Unsupported file extension '{ext or '(none)'}'.",
            hint=f"Supported extensions: {supported}.",
            code="unsupported_format",
        )
    return SUPPORTED_FORMATS[ext]


def _require_module(module_name: str, package: str, format_label: str) -> None:
    if importlib.util.find_spec(module_name) is None:
        raise LoadError(
            message=f"Missing optional dependency '{package}' required for {format_label} files.",
            hint=f"Install it with: uv add {package} (or pip install {package}).",
            code="missing_dependency",
            recovery={"package": package, "install_command": f"pip install {package}"},
        )


def _sniff_delimiter(sample_text: str, default: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(sample_text, delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        return default


def _read_delimited(
    path: Path,
    default_delim: str,
    encoding: str | None,
    delimiter: str | None,
    max_rows: int | None,
) -> tuple[pd.DataFrame, str, str, list[str]]:
    encodings = [encoding] if encoding else list(DEFAULT_ENCODINGS)
    last_decode_err: UnicodeDecodeError | None = None
    chosen_encoding: str | None = None
    sample_text = ""

    for enc in encodings:
        try:
            with path.open("r", encoding=enc) as fh:
                sample_text = fh.read(8192)
            chosen_encoding = enc
            break
        except UnicodeDecodeError as exc:
            last_decode_err = exc

    if chosen_encoding is None:
        raise LoadError(
            message="Could not decode text file with common encodings.",
            hint="Specify an explicit encoding (e.g. --encoding utf-8 or cp1252) in CLI or recovery options.",
            code="encoding_error",
            detail=str(last_decode_err or ""),
            recovery={"allow_delim_options": True},
        )

    chosen_delim = delimiter or _sniff_delimiter(sample_text, default_delim)
    warnings: list[str] = []
    if delimiter is None and chosen_delim != default_delim:
        warnings.append(f"Auto-detected delimiter {chosen_delim!r} instead of {default_delim!r}.")

    try:
        df = pd.read_csv(
            path,
            sep=chosen_delim,
            encoding=chosen_encoding,
            nrows=max_rows,
            low_memory=False,
        )
    except pd.errors.EmptyDataError as exc:
        raise LoadError(
            message="The file contains no parseable columns or rows.",
            hint="Check that the file has a header or tabular records, or try overriding the delimiter.",
            code="empty_data",
            detail=str(exc),
            recovery={"allow_delim_options": True, "encoding": chosen_encoding, "delimiter": chosen_delim},
        ) from exc
    except pd.errors.ParserError as exc:
        raise LoadError(
            message="Malformed delimited text while parsing records.",
            hint="Try overriding the delimiter or encoding, or inspect the reported row in the source file.",
            code="parser_error",
            detail=str(exc),
            recovery={"allow_delim_options": True, "encoding": chosen_encoding, "delimiter": chosen_delim},
        ) from exc
    except UnicodeDecodeError as exc:
        raise LoadError(
            message=f"Encoding '{chosen_encoding}' failed partway through the file.",
            hint="Try another encoding such as utf-8, cp1252, or latin-1.",
            code="encoding_error",
            detail=str(exc),
            recovery={"allow_delim_options": True, "encoding": chosen_encoding, "delimiter": chosen_delim},
        ) from exc

    return df, chosen_encoding, chosen_delim, warnings


def _read_excel(
    path: Path,
    sheet: str | None,
    max_rows: int | None,
) -> tuple[pd.DataFrame, str, list[str]]:
    ext = path.suffix.lower()
    if ext == ".xlsx":
        _require_module("openpyxl", "openpyxl", "Excel (.xlsx)")
    else:
        _require_module("xlrd", "xlrd", "Legacy Excel (.xls)")

    try:
        xls = pd.ExcelFile(path)
    except Exception as exc:
        raise LoadError(
            message="Could not open Excel workbook.",
            hint="Verify the file is a valid, unencrypted .xlsx/.xls workbook.",
            code="corrupt_file",
            detail=str(exc),
        ) from exc

    sheets = [str(s) for s in xls.sheet_names]
    if not sheets:
        raise LoadError(
            message="Excel workbook contains no sheets.",
            hint="Provide a workbook with at least one worksheet.",
            code="empty_data",
        )

    target_sheet = sheet if sheet is not None else sheets[0]
    if target_sheet not in sheets:
        raise LoadError(
            message=f"Worksheet '{target_sheet}' was not found.",
            hint=f"Available sheets: {', '.join(sheets)}.",
            code="invalid_sheet",
            recovery={"available_sheets": sheets},
        )

    df = xls.parse(sheet_name=target_sheet, nrows=max_rows)
    return df, target_sheet, sheets


def _read_json(path: Path, is_lines: bool, max_rows: int | None) -> pd.DataFrame:
    try:
        if is_lines:
            return pd.read_json(path, lines=True, nrows=max_rows)
        df = pd.read_json(path)
        return df.head(max_rows) if max_rows is not None else df
    except ValueError as exc:
        raise LoadError(
            message="Could not parse JSON as tabular records.",
            hint="Use a JSON array of objects (.json) or newline-delimited JSON records (.jsonl / .ndjson).",
            code="parser_error",
            detail=str(exc),
        ) from exc


def load_dataset(
    raw_path: str | Path,
    *,
    delimiter: str | None = None,
    encoding: str | None = None,
    sheet: str | None = None,
    max_rows: int | None = None,
) -> LoadedDataset:
    """Validate and safely load a supported tabular file in read-only mode."""
    path = Path(raw_path).expanduser()
    try:
        resolved = path.resolve()
    except OSError as exc:
        raise LoadError("Invalid dataset path.", "Check the path syntax.", "invalid_path", str(exc)) from exc

    if not resolved.exists():
        raise LoadError(
            message=f"File not found: {resolved}",
            hint="Verify the file path and try again.",
            code="not_found",
        )
    if not resolved.is_file():
        raise LoadError(
            message=f"Path is not a file: {resolved}",
            hint="Pass a path to a dataset file rather than a directory.",
            code="not_a_file",
        )

    fmt = detect_format(resolved)

    try:
        file_size = resolved.stat().st_size
        with resolved.open("rb"):
            pass
    except PermissionError as exc:
        raise LoadError(
            message=f"Permission denied reading '{resolved.name}'.",
            hint="Check file read permissions and try again.",
            code="permission_denied",
            detail=str(exc),
        ) from exc
    except OSError as exc:
        raise LoadError(
            message=f"Unable to access '{resolved.name}'.",
            hint="Check disk/path availability.",
            code="io_error",
            detail=str(exc),
        ) from exc

    if file_size == 0:
        raise LoadError(
            message=f"File '{resolved.name}' is empty (0 bytes).",
            hint="Provide a non-empty dataset file.",
            code="empty_file",
        )

    used_encoding: str | None = None
    used_delim: str | None = None
    used_sheet: str | None = None
    sheets: list[str] = []
    warnings: list[str] = []

    if fmt in ("csv", "tsv"):
        default_delim = "\t" if fmt == "tsv" else ","
        df, used_encoding, used_delim, warnings = _read_delimited(
            resolved, default_delim, encoding, delimiter, max_rows
        )
    elif fmt == "excel":
        df, used_sheet, sheets = _read_excel(resolved, sheet, max_rows)
    elif fmt == "parquet":
        _require_module("pyarrow", "pyarrow", "Parquet")
        try:
            df = pd.read_parquet(resolved)
        except Exception as exc:
            raise LoadError(
                message="Could not read Parquet file.",
                hint="Verify the file is a valid Parquet table.",
                code="corrupt_file",
                detail=str(exc),
            ) from exc
        if max_rows is not None:
            df = df.head(max_rows)
    elif fmt == "feather":
        _require_module("pyarrow", "pyarrow", "Feather/Arrow")
        try:
            df = pd.read_feather(resolved)
        except Exception as exc:
            raise LoadError(
                message="Could not read Feather/Arrow file.",
                hint="Verify the file is a valid Feather/IPC table.",
                code="corrupt_file",
                detail=str(exc),
            ) from exc
        if max_rows is not None:
            df = df.head(max_rows)
    elif fmt in ("json", "jsonl"):
        df = _read_json(resolved, is_lines=(fmt == "jsonl"), max_rows=max_rows)
    else:
        raise LoadError(f"Unsupported format '{fmt}'.", "Choose a supported file type.", "unsupported_format")

    if len(df.columns) == 0 or len(df) == 0:
        raise LoadError(
            message=f"No tabular rows found in '{resolved.name}'.",
            hint="Select a non-empty sheet or provide a file with at least one data row.",
            code="empty_table",
            recovery={"available_sheets": sheets, "allow_delim_options": fmt in ("csv", "tsv")},
        )

    # Ensure column names are unique strings so JSON/preview/filtering stay unambiguous.
    seen: dict[str, int] = {}
    clean_cols: list[str] = []
    for raw_col in df.columns:
        base = str(raw_col) if raw_col is not None and str(raw_col) != "" else "unnamed"
        count = seen.get(base, 0) + 1
        seen[base] = count
        clean_cols.append(base if count == 1 else f"{base}_{count}")
    if clean_cols != list(df.columns):
        df.columns = clean_cols

    is_limited = max_rows is not None and len(df) >= max_rows
    if is_limited:
        warnings.append(f"Loaded first {max_rows:,} rows only (sampling/row limit active).")

    return LoadedDataset(
        df=df,
        path=resolved,
        format_name=fmt,
        file_size_bytes=file_size,
        encoding=used_encoding,
        delimiter=used_delim,
        sheet_name=used_sheet,
        available_sheets=sheets,
        is_row_limited=is_limited,
        row_limit=max_rows,
        warnings=warnings,
    )
