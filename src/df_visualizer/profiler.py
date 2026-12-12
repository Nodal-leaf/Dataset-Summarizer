"""Dataset profiling, statistical summaries, relationships, and quality checks."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from df_visualizer.loader import LoadedDataset

SAMPLE_THRESHOLD = 100_000
CORR_SAMPLE_THRESHOLD = 50_000
SCATTER_MAX_POINTS = 1_500
MIN_VALID_PAIRS = 5
DUPLICATE_ROW_BUDGET = 200_000


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _human_bytes(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{num_bytes} B"


def _truncate(val: Any, limit: int = 80) -> str:
    text = str(val)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _format_scalar(val: Any) -> Any:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return None
    if pd.isna(val):
        return None
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        return _safe_float(val)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if isinstance(val, pd.Timestamp):
        return val.isoformat()
    return str(val)


def infer_readable_type(series: pd.Series, distinct_count: int, non_null: int) -> str:
    """Map pandas dtype to a plain-language column type."""
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return "boolean"
    if pd.api.types.is_integer_dtype(dtype):
        return "integer"
    if pd.api.types.is_float_dtype(dtype):
        return "decimal"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "date/time"
    if isinstance(dtype, pd.CategoricalDtype):
        return "category"
    if pd.api.types.is_string_dtype(dtype) or dtype == object:
        # Check if object column actually holds unhashable / non-string objects.
        sample = series.dropna().head(50)
        if len(sample) > 0 and not all(isinstance(v, str) for v in sample):
            if all(isinstance(v, bool) for v in sample):
                return "boolean"
            return "other"
        if non_null >= 2 and distinct_count <= 30 and (distinct_count / non_null) <= 0.5:
            return "category"
        return "text"
    return "other"


def _numeric_summary(series: pd.Series) -> dict[str, Any]:
    nums = pd.to_numeric(series, errors="coerce")
    is_finite = np.isfinite(nums.to_numpy(dtype="float64", na_value=np.nan))
    non_finite_count = int((nums.notna() & ~pd.Series(is_finite, index=nums.index)).sum())
    clean = nums[is_finite]

    if len(clean) == 0:
        return {
            "count": 0,
            "non_finite_count": non_finite_count,
            "histogram": [],
            "outlier_count": 0,
            "outlier_pct": 0.0,
        }

    q25, median, q75 = clean.quantile([0.25, 0.5, 0.75]).tolist()
    iqr = q75 - q25
    low_bound = q25 - 1.5 * iqr
    high_bound = q75 + 1.5 * iqr
    outlier_mask = (clean < low_bound) | (clean > high_bound)
    outlier_count = int(outlier_mask.sum())

    vmin = float(clean.min())
    vmax = float(clean.max())
    if vmin == vmax:
        bins = [{"x0": _safe_float(vmin), "x1": _safe_float(vmax), "count": int(len(clean))}]
    else:
        n_bins = min(16, max(5, int(round(math.log2(len(clean)) + 1))))
        counts, edges = np.histogram(clean.to_numpy(dtype="float64"), bins=n_bins)
        bins = [
            {"x0": _safe_float(edges[i]), "x1": _safe_float(edges[i + 1]), "count": int(counts[i])}
            for i in range(len(counts))
        ]

    return {
        "count": int(len(clean)),
        "mean": _safe_float(clean.mean()),
        "std": _safe_float(clean.std(ddof=1)) if len(clean) > 1 else 0.0,
        "min": _safe_float(vmin),
        "q25": _safe_float(q25),
        "median": _safe_float(median),
        "q75": _safe_float(q75),
        "max": _safe_float(vmax),
        "iqr": _safe_float(iqr),
        "outlier_low": _safe_float(low_bound),
        "outlier_high": _safe_float(high_bound),
        "outlier_count": outlier_count,
        "outlier_pct": round(100.0 * outlier_count / len(clean), 2),
        "zero_count": int((clean == 0).sum()),
        "negative_count": int((clean < 0).sum()),
        "non_finite_count": non_finite_count,
        "histogram": bins,
    }


def _datetime_summary(series: pd.Series) -> dict[str, Any]:
    dt = pd.to_datetime(series, errors="coerce").dropna()
    if len(dt) == 0:
        return {"count": 0, "min": None, "max": None, "time_bins": []}

    tmin = dt.min()
    tmax = dt.max()
    span_days = float((tmax - tmin).total_seconds() / 86400.0)
    time_bins: list[dict[str, Any]] = []
    if len(dt) >= 3 and tmin < tmax:
        n_bins = min(16, max(4, dt.nunique()))
        total_sec = (tmax - tmin).total_seconds()
        bin_edges = np.linspace(0.0, total_sec, n_bins + 1)
        counts, _ = np.histogram((dt - tmin).dt.total_seconds().to_numpy(), bins=bin_edges)
        edges = [tmin + pd.Timedelta(seconds=float(s)) for s in bin_edges]
        fmt = "%Y-%m-%d %H:%M" if span_days < 3 else "%Y-%m-%d"
        for i, c in enumerate(counts):
            time_bins.append(
                {
                    "label": edges[i].strftime(fmt),
                    "start": edges[i].isoformat(),
                    "end": edges[i + 1].isoformat(),
                    "count": int(c),
                }
            )

    return {
        "count": int(len(dt)),
        "min": tmin.isoformat(),
        "max": tmax.isoformat(),
        "span_days": round(span_days, 2),
        "time_bins": time_bins,
    }


def _boolean_summary(series: pd.Series) -> dict[str, Any]:
    total = len(series)
    non_null = series.dropna()
    true_count = int((non_null == True).sum())  # noqa: E712
    false_count = int((non_null == False).sum())  # noqa: E712
    null_count = int(total - len(non_null))
    denom = max(total, 1)
    return {
        "true_count": true_count,
        "false_count": false_count,
        "null_count": null_count,
        "true_pct": round(100.0 * true_count / denom, 2),
        "false_pct": round(100.0 * false_count / denom, 2),
        "null_pct": round(100.0 * null_count / denom, 2),
    }


def _detect_coercion_notes(series: pd.Series) -> tuple[list[str], dict[str, Any] | None]:
    """Check if a text column looks mostly numeric or datetime with some failed parses."""
    sample = series.dropna().astype(str).str.strip()
    sample = sample[sample != ""]
    if len(sample) < 5:
        return [], None
    if len(sample) > 5_000:
        sample = sample.sample(5_000, random_state=42)

    num_parsed = pd.to_numeric(sample, errors="coerce")
    num_ok = int(num_parsed.notna().sum())
    if 0.6 <= (num_ok / len(sample)) < 1.0:
        fail_count = int(len(sample) - num_ok)
        note = (
            f"Mixed format: {num_ok} of {len(sample)} sampled non-blank values parse as numbers; "
            f"{fail_count} fail numeric parsing."
        )
        return [note], {"kind": "numeric", "sampled_failures": fail_count, "sampled_total": int(len(sample))}

    dt_parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    dt_ok = int(dt_parsed.notna().sum())
    if 0.6 <= (dt_ok / len(sample)) < 1.0:
        fail_count = int(len(sample) - dt_ok)
        note = (
            f"Mixed date format: {dt_ok} of {len(sample)} sampled non-blank values parse as dates; "
            f"{fail_count} fail date parsing."
        )
        return [note], {"kind": "datetime", "sampled_failures": fail_count, "sampled_total": int(len(sample))}

    return [], None


def profile_column(df: pd.DataFrame, col: str, sample_df: pd.DataFrame | None) -> dict[str, Any]:
    """Compute a complete statistical and quality profile for one column."""
    series = df[col]
    work = sample_df[col] if sample_df is not None else series
    is_approx = sample_df is not None

    total = len(series)
    missing = int(series.isna().sum())
    non_null = total - missing
    missing_pct = round(100.0 * missing / max(total, 1), 2)

    blank_count = 0
    if pd.api.types.is_string_dtype(series.dtype) or series.dtype == object:
        non_na = series.dropna()
        if len(non_na) > 0:
            str_vals = non_na.astype(str)
            blank_count = int((str_vals.str.strip() == "").sum())
    blank_pct = round(100.0 * blank_count / max(total, 1), 2)

    work_non_null = work.dropna()
    try:
        distinct_count = int(work_non_null.nunique())
    except TypeError:
        distinct_count = int(work_non_null.astype(str).nunique())
    distinct_pct = round(100.0 * distinct_count / max(len(work_non_null), 1), 2) if len(work_non_null) > 0 else 0.0

    readable_type = infer_readable_type(series, distinct_count, len(work_non_null))
    source_dtype = str(series.dtype)

    is_constant = non_null > 0 and distinct_count <= 1
    is_near_unique = len(work_non_null) >= 20 and (distinct_count / len(work_non_null)) >= 0.98
    is_high_cardinality = readable_type == "text" and distinct_count > 50 and (distinct_count / max(len(work_non_null), 1)) > 0.3

    type_notes: list[str] = []
    coercion_issue: dict[str, Any] | None = None
    if is_constant:
        type_notes.append("Constant column: all non-null values are identical.")
    if is_near_unique:
        type_notes.append("Near-unique (≥98% distinct among non-null values): likely identifier column.")
    if is_high_cardinality:
        type_notes.append("High-cardinality text: category bar chart omitted to avoid clutter.")
    if readable_type in ("text", "category"):
        c_notes, coercion_issue = _detect_coercion_notes(series)
        type_notes.extend(c_notes)

    # Frequent values (top 10)
    frequent_values: list[dict[str, Any]] = []
    other_count = 0
    if len(work_non_null) > 0:
        try:
            vc = work_non_null.value_counts(dropna=True)
        except TypeError:
            vc = work_non_null.astype(str).value_counts(dropna=True)
        top = vc.head(10)
        top_sum = int(top.sum())
        other_count = int(len(work_non_null) - top_sum)
        for val, cnt in top.items():
            full_str = str(val)
            frequent_values.append(
                {
                    "value": _format_scalar(val),
                    "label": _truncate(full_str, 60),
                    "full_label": _truncate(full_str, 500),
                    "count": int(cnt),
                    "pct": round(100.0 * int(cnt) / max(len(work_non_null), 1), 2),
                }
            )

    # Actual sample values
    sample_values: list[dict[str, str]] = []
    if len(work_non_null) > 0:
        for val in work_non_null.head(6).tolist():
            s = str(val)
            sample_values.append({"display": _truncate(s, 80), "full": _truncate(s, 500)})

    summary: dict[str, Any] = {}
    if readable_type in ("integer", "decimal"):
        summary = _numeric_summary(work)
        if summary.get("non_finite_count", 0) > 0:
            type_notes.append(f"Contains {summary['non_finite_count']} non-finite (±Inf) numeric values.")
    elif readable_type == "date/time":
        summary = _datetime_summary(work)
    elif readable_type == "boolean":
        summary = _boolean_summary(work)
    else:
        summary = {
            "top_categories": [] if is_high_cardinality else frequent_values[:10],
            "other_count": other_count,
            "chart_suppressed": is_high_cardinality,
        }

    return {
        "name": col,
        "inferred_type": readable_type,
        "source_dtype": source_dtype,
        "count": total,
        "non_null": non_null,
        "missing": missing,
        "missing_pct": missing_pct,
        "blank_count": blank_count,
        "blank_pct": blank_pct,
        "distinct_count": distinct_count,
        "distinct_pct": distinct_pct,
        "is_approximate": is_approx,
        "sample_size": len(work) if is_approx else total,
        "is_constant": is_constant,
        "is_near_unique": is_near_unique,
        "is_high_cardinality": is_high_cardinality,
        "type_notes": type_notes,
        "coercion_issue": coercion_issue,
        "frequent_values": frequent_values,
        "other_count": other_count,
        "sample_values": sample_values,
        "summary": summary,
    }


def _build_quality_checks(df: pd.DataFrame, columns: list[dict[str, Any]], dup_count: int | None) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    if dup_count and dup_count > 0:
        checks.append(
            {
                "id": "duplicate_rows",
                "severity": "Potential issue",
                "title": f"{dup_count:,} exact duplicate row{'s' if dup_count != 1 else ''}",
                "rule": "Rows with identical values across every column.",
                "count": dup_count,
                "column": None,
                "action": {"type": "special", "special": "duplicates"},
            }
        )

    for col in columns:
        cname = col["name"]
        if col["missing"] > 0:
            checks.append(
                {
                    "id": f"missing_{cname}",
                    "severity": "Potential issue" if col["missing_pct"] >= 20 else "Check",
                    "title": f"{cname}: {col['missing']:,} missing value{'s' if col['missing'] != 1 else ''} ({col['missing_pct']}%)",
                    "rule": "Cells containing null / NaN / NaT.",
                    "count": col["missing"],
                    "column": cname,
                    "action": {"type": "filter", "column": cname, "op": "is_null"},
                }
            )
        if col["blank_count"] > 0:
            checks.append(
                {
                    "id": f"blank_{cname}",
                    "severity": "Check",
                    "title": f"{cname}: {col['blank_count']:,} blank string{'s' if col['blank_count'] != 1 else ''} ({col['blank_pct']}%)",
                    "rule": "Non-null text cells that are empty or whitespace-only.",
                    "count": col["blank_count"],
                    "column": cname,
                    "action": {"type": "filter", "column": cname, "op": "is_blank"},
                }
            )
        if col["coercion_issue"]:
            ci = col["coercion_issue"]
            checks.append(
                {
                    "id": f"coercion_{cname}",
                    "severity": "Potential issue",
                    "title": f"{cname}: mixed {ci['kind']} formatting ({ci['sampled_failures']} failed in sample)",
                    "rule": f"≥60% of sampled non-blank strings parse as {ci['kind']}, while {ci['sampled_failures']} fail.",
                    "count": ci["sampled_failures"],
                    "column": cname,
                    "action": {"type": "special", "special": f"coercion_{ci['kind']}", "column": cname},
                }
            )
        summary = col["summary"]
        if col["inferred_type"] in ("integer", "decimal") and summary.get("non_finite_count", 0) > 0:
            nf = summary["non_finite_count"]
            checks.append(
                {
                    "id": f"non_finite_{cname}",
                    "severity": "Potential issue",
                    "title": f"{cname}: {nf:,} non-finite (±Inf) value{'s' if nf != 1 else ''}",
                    "rule": "Floating-point Inf or -Inf values excluded from mean/histogram.",
                    "count": nf,
                    "column": cname,
                    "action": {"type": "filter", "column": cname, "op": "non_finite"},
                }
            )
        if col["inferred_type"] in ("integer", "decimal") and summary.get("outlier_count", 0) > 0:
            oc = summary["outlier_count"]
            checks.append(
                {
                    "id": f"outliers_{cname}",
                    "severity": "Check",
                    "title": f"{cname}: {oc:,} outlier candidate{'s' if oc != 1 else ''} ({summary['outlier_pct']}%)",
                    "rule": f"1.5×IQR rule: outside [{summary['outlier_low']:.4g}, {summary['outlier_high']:.4g}].",
                    "count": oc,
                    "column": cname,
                    "action": {
                        "type": "filter",
                        "column": cname,
                        "op": "outlier",
                        "low": summary["outlier_low"],
                        "high": summary["outlier_high"],
                    },
                }
            )
        if col["is_constant"]:
            checks.append(
                {
                    "id": f"constant_{cname}",
                    "severity": "Info",
                    "title": f"{cname}: constant column (only 1 distinct non-null value)",
                    "rule": "Columns with zero variance carry no distinguishing signal.",
                    "count": col["non_null"],
                    "column": cname,
                    "action": {"type": "column", "column": cname},
                }
            )
        elif col["is_near_unique"]:
            checks.append(
                {
                    "id": f"near_unique_{cname}",
                    "severity": "Info",
                    "title": f"{cname}: near-unique ({col['distinct_pct']}% distinct)",
                    "rule": "≥98% distinct among ≥20 non-null rows; candidate identifier column.",
                    "count": col["distinct_count"],
                    "column": cname,
                    "action": {"type": "column", "column": cname},
                }
            )

    priority = {"Potential issue": 0, "Check": 1, "Info": 2}
    checks.sort(key=lambda c: (priority.get(c["severity"], 3), -c["count"]))
    return checks


def _build_missingness_matrix(df: pd.DataFrame) -> dict[str, Any]:
    rows, cols = df.shape
    if cols > 25 or rows > 200:
        return {
            "mode": "omitted",
            "reason": f"Matrix omitted ({rows:,} rows × {cols} cols) to keep display legible; showing ranked bars instead.",
            "columns": [],
            "rows": [],
        }

    # For 101..200 rows, sample 100 evenly spaced rows so the compact grid stays fast & crisp.
    if rows > 100:
        idx = np.linspace(0, rows - 1, 100, dtype=int)
        sub = df.iloc[idx]
        mode = "sampled"
    else:
        sub = df
        mode = "exact"

    matrix_cols = list(sub.columns)
    matrix_rows = [
        {"row": int(r_idx) + 1, "missing": [bool(v) for v in row]}
        for r_idx, row in zip(sub.index.tolist(), sub.isna().to_numpy())
    ]
    return {
        "mode": mode,
        "reason": f"Showing {len(matrix_rows)} of {rows:,} rows." if mode == "sampled" else f"Exact grid of all {rows} rows.",
        "columns": matrix_cols,
        "rows": matrix_rows,
    }


def profile_dataset(loaded: LoadedDataset) -> dict[str, Any]:
    """Compute overview, column profiles, missingness, and quality checks."""
    df = loaded.df
    rows, cols = df.shape
    memory_bytes = int(df.memory_usage(deep=True).sum())

    sample_df = df.sample(SAMPLE_THRESHOLD, random_state=42) if rows > SAMPLE_THRESHOLD else None
    columns = [profile_column(df, col, sample_df) for col in df.columns]

    type_mix: dict[str, int] = {}
    for c in columns:
        t = c["inferred_type"]
        type_mix[t] = type_mix.get(t, 0) + 1

    total_cells = rows * cols
    missing_cells = int(sum(c["missing"] for c in columns))
    blank_cells = int(sum(c["blank_count"] for c in columns))
    missing_pct = round(100.0 * missing_cells / max(total_cells, 1), 2)

    dup_count: int | None = None
    dup_pct: float | None = None
    dup_note = ""
    if rows <= DUPLICATE_ROW_BUDGET:
        try:
            dup_count = int(df.duplicated().sum())
            dup_pct = round(100.0 * dup_count / max(rows, 1), 2)
        except TypeError:
            dup_note = "Skipped (unhashable object values in one or more columns)."
    else:
        dup_note = f"Skipped exact duplicate scan because dataset exceeds {DUPLICATE_ROW_BUDGET:,} rows."

    missingness_ranked = sorted(
        [
            {
                "name": c["name"],
                "missing": c["missing"],
                "missing_pct": c["missing_pct"],
                "blank_count": c["blank_count"],
                "blank_pct": c["blank_pct"],
            }
            for c in columns
        ],
        key=lambda x: (-x["missing"], -x["blank_count"], x["name"]),
    )

    quality_checks = _build_quality_checks(df, columns, dup_count)

    return {
        "source": {
            "filename": loaded.path.name,
            "path": str(loaded.path),
            "format": loaded.format_name,
            "file_size_bytes": loaded.file_size_bytes,
            "file_size_human": _human_bytes(loaded.file_size_bytes),
            "encoding": loaded.encoding,
            "delimiter": loaded.delimiter,
            "sheet_name": loaded.sheet_name,
            "available_sheets": loaded.available_sheets,
            "is_row_limited": loaded.is_row_limited,
            "row_limit": loaded.row_limit,
            "warnings": loaded.warnings,
        },
        "overview": {
            "rows": rows,
            "columns": cols,
            "total_cells": total_cells,
            "memory_bytes": memory_bytes,
            "memory_human": _human_bytes(memory_bytes),
            "memory_note": "Estimated pandas in-memory footprint (deep).",
            "type_mix": type_mix,
            "missing_cells": missing_cells,
            "missing_pct": missing_pct,
            "blank_cells": blank_cells,
            "missing_rule": "Missing cells count true nulls (NaN/NaT/None); empty or whitespace-only strings are tracked separately as blanks.",
            "duplicate_rows": dup_count,
            "duplicate_pct": dup_pct,
            "duplicate_note": dup_note,
            "is_sampled_profile": sample_df is not None,
            "profile_sample_rows": len(sample_df) if sample_df is not None else rows,
        },
        "columns": columns,
        "missingness": {
            "ranked": missingness_ranked,
            "matrix": _build_missingness_matrix(df),
        },
        "quality_checks": quality_checks,
    }


def compute_relationships(
    df: pd.DataFrame,
    columns_meta: list[dict[str, Any]],
    method: str = "pearson",
    num_col: str | None = None,
    cat_col: str | None = None,
    cat_a: str | None = None,
    cat_b: str | None = None,
) -> dict[str, Any]:
    """Compute numeric correlation matrix plus optional grouped & categorical comparisons."""
    corr_method = "spearman" if method == "spearman" else "pearson"
    sampled = len(df) > CORR_SAMPLE_THRESHOLD
    work = df.sample(CORR_SAMPLE_THRESHOLD, random_state=42) if sampled else df

    numeric_cols = [c["name"] for c in columns_meta if c["inferred_type"] in ("integer", "decimal")]
    cat_cols = [c["name"] for c in columns_meta if c["inferred_type"] in ("category", "boolean")]

    included_num: list[str] = []
    excluded_num: list[dict[str, str]] = []
    num_frame = pd.DataFrame(index=work.index)

    for col in numeric_cols:
        s = pd.to_numeric(work[col], errors="coerce")
        s = s.where(np.isfinite(s), np.nan)
        valid = int(s.notna().sum())
        if valid < MIN_VALID_PAIRS:
            excluded_num.append({"name": col, "reason": f"Fewer than {MIN_VALID_PAIRS} finite values ({valid})."})
        elif s.nunique(dropna=True) <= 1:
            excluded_num.append({"name": col, "reason": "Zero variance (constant column)."})
        else:
            included_num.append(col)
            num_frame[col] = s

    matrix: list[list[dict[str, Any]]] = []
    if len(included_num) >= 2:
        corr_df = num_frame.corr(method=corr_method, min_periods=MIN_VALID_PAIRS)
        valid_mask = num_frame.notna().to_numpy(dtype=np.int32)
        pair_counts = valid_mask.T @ valid_mask
        for i, ci in enumerate(included_num):
            row_cells: list[dict[str, Any]] = []
            for j, cj in enumerate(included_num):
                r_val = _safe_float(corr_df.loc[ci, cj])
                row_cells.append(
                    {
                        "x": ci,
                        "y": cj,
                        "r": round(r_val, 4) if r_val is not None else None,
                        "n_pairs": int(pair_counts[i, j]),
                    }
                )
            matrix.append(row_cells)

    # Numeric vs Categorical grouped summary
    sel_num = num_col if num_col in included_num else (included_num[0] if included_num else None)
    sel_cat = cat_col if cat_col in cat_cols else (cat_cols[0] if cat_cols else None)
    num_vs_cat: dict[str, Any] | None = None
    if sel_num and sel_cat:
        sub = pd.DataFrame(
            {
                "num": pd.to_numeric(work[sel_num], errors="coerce"),
                "cat": work[sel_cat],
            }
        ).dropna()
        sub = sub[np.isfinite(sub["num"])]
        if len(sub) > 0:
            top_cats = sub["cat"].value_counts().head(10).index.tolist()
            groups: list[dict[str, Any]] = []
            for cat_val in top_cats:
                g = sub.loc[sub["cat"] == cat_val, "num"]
                q25, med, q75 = g.quantile([0.25, 0.5, 0.75]).tolist()
                groups.append(
                    {
                        "category": _truncate(cat_val, 40),
                        "count": int(len(g)),
                        "min": _safe_float(g.min()),
                        "q25": _safe_float(q25),
                        "median": _safe_float(med),
                        "q75": _safe_float(q75),
                        "max": _safe_float(g.max()),
                        "mean": _safe_float(g.mean()),
                    }
                )
            num_vs_cat = {"num_col": sel_num, "cat_col": sel_cat, "groups": groups}

    # Low-cardinality Categorical vs Categorical contingency (<= 12 distinct each)
    low_card_cats = [
        c["name"] for c in columns_meta if c["inferred_type"] in ("category", "boolean") and 2 <= c["distinct_count"] <= 12
    ]
    cat_pair: dict[str, Any] | None = None
    if len(low_card_cats) >= 2:
        ca = cat_a if cat_a in low_card_cats else low_card_cats[0]
        cb = cat_b if (cat_b in low_card_cats and cat_b != ca) else next(c for c in low_card_cats if c != ca)
        ct = pd.crosstab(work[ca].astype(str), work[cb].astype(str))
        cat_pair = {
            "cat_a": ca,
            "cat_b": cb,
            "rows": [str(r) for r in ct.index.tolist()],
            "cols": [str(c) for c in ct.columns.tolist()],
            "counts": [[int(v) for v in row] for row in ct.to_numpy()],
        }

    return {
        "method": corr_method,
        "min_valid_pairs": MIN_VALID_PAIRS,
        "sampled": sampled,
        "sampled_rows": len(work),
        "total_rows": len(df),
        "notice": "Correlation measures linear/monotonic association only and does not imply causation.",
        "numeric_columns": included_num,
        "excluded_numeric": excluded_num,
        "matrix": matrix,
        "categorical_columns": cat_cols,
        "low_card_categorical_columns": low_card_cats,
        "num_vs_cat": num_vs_cat,
        "cat_pair": cat_pair,
    }


def compute_scatter(df: pd.DataFrame, x_col: str, y_col: str) -> dict[str, Any]:
    """Return bounded scatter points for two numeric columns."""
    if x_col not in df.columns or y_col not in df.columns:
        raise ValueError("Requested column does not exist in dataset.")
    xs = pd.to_numeric(df[x_col], errors="coerce")
    ys = pd.to_numeric(df[y_col], errors="coerce")
    valid = xs.notna() & ys.notna() & np.isfinite(xs) & np.isfinite(ys)
    valid_df = pd.DataFrame({"x": xs[valid], "y": ys[valid], "row": df.index[valid] + 1})
    valid_count = len(valid_df)
    sampled = valid_count > SCATTER_MAX_POINTS
    if sampled:
        valid_df = valid_df.sample(SCATTER_MAX_POINTS, random_state=42)
    points = [
        [_safe_float(r.x), _safe_float(r.y), int(r.row)]
        for r in valid_df.itertuples(index=False)
    ]
    return {
        "x_col": x_col,
        "y_col": y_col,
        "valid_pairs": valid_count,
        "sampled": sampled,
        "plotted_points": len(points),
        "points": points,
    }


def _apply_filter_mask(df: pd.DataFrame, flt: dict[str, Any]) -> pd.Series:
    col = flt.get("column")
    op = flt.get("op")
    if col not in df.columns:
        return pd.Series(True, index=df.index)
    s = df[col]

    if op == "is_null":
        return s.isna()
    if op == "not_null":
        return s.notna()
    if op == "is_blank":
        return s.notna() & (s.astype(str).str.strip() == "")
    if op == "non_finite":
        nums = pd.to_numeric(s, errors="coerce")
        return nums.notna() & ~np.isfinite(nums)
    if op == "outlier":
        nums = pd.to_numeric(s, errors="coerce")
        low = flt.get("low")
        high = flt.get("high")
        mask = pd.Series(False, index=df.index)
        if low is not None:
            mask |= nums < float(low)
        if high is not None:
            mask |= nums > float(high)
        return mask & nums.notna() & np.isfinite(nums)
    if op == "contains":
        q = str(flt.get("value", "")).lower()
        return s.notna() & s.astype(str).str.lower().str.contains(q, regex=False)
    if op == "eq":
        val = flt.get("value")
        if val is None:
            return s.isna()
        return s.notna() & (s.astype(str) == str(val))
    if op == "in":
        vals = {str(v) for v in (flt.get("values") or [])}
        if not vals:
            return pd.Series(True, index=df.index)
        return s.notna() & s.astype(str).isin(vals)
    if op == "range":
        vmin = flt.get("min")
        vmax = flt.get("max")
        if pd.api.types.is_datetime64_any_dtype(s.dtype):
            vals = pd.to_datetime(s, errors="coerce")
            mask = vals.notna()
            if vmin not in (None, ""):
                mask &= vals >= pd.to_datetime(vmin)
            if vmax not in (None, ""):
                mask &= vals <= pd.to_datetime(vmax)
            return mask
        nums = pd.to_numeric(s, errors="coerce")
        mask = nums.notna() & np.isfinite(nums)
        if vmin not in (None, ""):
            mask &= nums >= float(vmin)
        if vmax not in (None, ""):
            mask &= nums <= float(vmax)
        return mask
    return pd.Series(True, index=df.index)


def _cell_payload(val: Any) -> dict[str, str]:
    if val is None or pd.isna(val):
        return {"display": "NULL", "full": "NULL", "kind": "null"}
    if isinstance(val, (float, np.floating)) and not math.isfinite(float(val)):
        txt = str(val)
        return {"display": txt, "full": txt, "kind": "invalid"}
    if isinstance(val, str) and val.strip() == "":
        return {"display": "BLANK" if val == "" else "WS", "full": repr(val), "kind": "blank"}
    txt = val.isoformat() if isinstance(val, pd.Timestamp) else str(val)
    return {"display": _truncate(txt, 100), "full": _truncate(txt, 2000), "kind": "value"}


def query_preview(
    df: pd.DataFrame,
    *,
    page: int = 1,
    page_size: int = 50,
    sort_col: str | None = None,
    sort_dir: str = "asc",
    filters: list[dict[str, Any]] | None = None,
    special: dict[str, Any] | None = None,
    cols: list[str] | None = None,
) -> dict[str, Any]:
    """Return a filtered, sorted, paged slice of the dataset with cell metadata."""
    mask = pd.Series(True, index=df.index)

    if special:
        kind = special.get("special")
        if kind == "duplicates":
            try:
                mask &= df.duplicated(keep=False)
            except TypeError:
                mask &= pd.Series(False, index=df.index)
        elif kind in ("coercion_numeric", "coercion_datetime"):
            scol = special.get("column")
            if scol in df.columns:
                s = df[scol]
                non_blank = s.notna() & (s.astype(str).str.strip() != "")
                if kind == "coercion_numeric":
                    failed = pd.to_numeric(s, errors="coerce").isna()
                else:
                    failed = pd.to_datetime(s, errors="coerce", format="mixed").isna()
                mask &= non_blank & failed

    for flt in filters or []:
        mask &= _apply_filter_mask(df, flt)

    view = df.loc[mask]
    filtered_rows = len(view)

    if sort_col and sort_col in view.columns:
        ascending = sort_dir != "desc"
        try:
            view = view.sort_values(by=sort_col, ascending=ascending, kind="mergesort", na_position="last")
        except TypeError:
            # Mixed uncomparable objects fallback to string sort.
            order = view[sort_col].astype(str).sort_values(ascending=ascending, kind="mergesort").index
            view = view.loc[order]

    page_size = max(1, min(int(page_size), 200))
    total_pages = max(1, math.ceil(filtered_rows / page_size))
    page = max(1, min(int(page), total_pages))
    start = (page - 1) * page_size
    end = start + page_size

    visible_cols = [c for c in (cols or list(df.columns)) if c in df.columns]
    if not visible_cols:
        visible_cols = list(df.columns)

    page_slice = view[visible_cols].iloc[start:end]
    rows_out = [
        {
            "row_num": int(idx) + 1,
            "cells": [_cell_payload(val) for val in row_vals],
        }
        for idx, row_vals in zip(page_slice.index.tolist(), page_slice.itertuples(index=False, name=None))
    ]

    return {
        "total_rows": len(df),
        "filtered_rows": filtered_rows,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "columns": visible_cols,
        "rows": rows_out,
    }
