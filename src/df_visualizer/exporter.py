"""Self-contained HTML, versioned JSON, and column-summary CSV report exporters."""

from __future__ import annotations

import csv
import html
import io
import json
from datetime import datetime, timezone
from typing import Any

import pandas as pd

SCHEMA_VERSION = "1.0"


def _generated_at() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def export_json(
    profile: dict[str, Any],
    *,
    df: pd.DataFrame | None = None,
    include_rows: bool = False,
    max_included_rows: int = 1000,
) -> tuple[bytes, str, str]:
    """Return (bytes, content_type, filename) for versioned JSON profile."""
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": _generated_at(),
        "analysis_settings": {
            "include_raw_rows": include_rows,
            "is_row_limited": profile["source"]["is_row_limited"],
            "row_limit": profile["source"]["row_limit"],
            "is_sampled_profile": profile["overview"]["is_sampled_profile"],
            "profile_sample_rows": profile["overview"]["profile_sample_rows"],
            "missing_rule": profile["overview"]["missing_rule"],
        },
        "source": profile["source"],
        "overview": profile["overview"],
        "columns": profile["columns"],
        "missingness": profile["missingness"],
        "quality_checks": profile["quality_checks"],
    }
    if include_rows and df is not None:
        subset = df.head(max_included_rows)
        payload["sample_rows_included"] = len(subset)
        payload["rows"] = json.loads(subset.to_json(orient="records", date_format="iso"))

    data = json.dumps(payload, indent=2, allow_nan=False).encode("utf-8")
    stem = profile["source"]["filename"].rsplit(".", 1)[0]
    return data, "application/json; charset=utf-8", f"{stem}_profile.json"


def export_csv(profile: dict[str, Any]) -> tuple[bytes, str, str]:
    """Return one-row-per-column summary CSV bytes."""
    generated_at = _generated_at()
    source_name = profile["source"]["filename"]

    fieldnames = [
        "column_name",
        "inferred_type",
        "source_dtype",
        "total_rows",
        "non_null_count",
        "missing_count",
        "missing_pct",
        "blank_count",
        "distinct_count",
        "distinct_pct",
        "is_constant",
        "is_near_unique",
        "mean",
        "std",
        "min",
        "q25",
        "median",
        "q75",
        "max",
        "outlier_count",
        "source_filename",
        "generated_at",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for col in profile["columns"]:
        s = col["summary"]
        is_num = col["inferred_type"] in ("integer", "decimal")
        is_dt = col["inferred_type"] == "date/time"
        writer.writerow(
            {
                "column_name": col["name"],
                "inferred_type": col["inferred_type"],
                "source_dtype": col["source_dtype"],
                "total_rows": col["count"],
                "non_null_count": col["non_null"],
                "missing_count": col["missing"],
                "missing_pct": col["missing_pct"],
                "blank_count": col["blank_count"],
                "distinct_count": col["distinct_count"],
                "distinct_pct": col["distinct_pct"],
                "is_constant": col["is_constant"],
                "is_near_unique": col["is_near_unique"],
                "mean": s.get("mean") if is_num else "",
                "std": s.get("std") if is_num else "",
                "min": s.get("min") if (is_num or is_dt) else "",
                "q25": s.get("q25") if is_num else "",
                "median": s.get("median") if is_num else "",
                "q75": s.get("q75") if is_num else "",
                "max": s.get("max") if (is_num or is_dt) else "",
                "outlier_count": s.get("outlier_count") if is_num else "",
                "source_filename": source_name,
                "generated_at": generated_at,
            }
        )
    stem = source_name.rsplit(".", 1)[0]
    return buf.getvalue().encode("utf-8"), "text/csv; charset=utf-8", f"{stem}_summary.csv"


def _mini_svg_bar(col: dict[str, Any]) -> str:
    s = col["summary"]
    itype = col["inferred_type"]
    vals: list[int] = []
    if itype in ("integer", "decimal"):
        vals = [int(b["count"]) for b in s.get("histogram", [])]
    elif itype == "date/time":
        vals = [int(b["count"]) for b in s.get("time_bins", [])]
    elif itype == "boolean":
        vals = [s.get("true_count", 0), s.get("false_count", 0), s.get("null_count", 0)]
    else:
        vals = [int(c["count"]) for c in s.get("top_categories", [])[:8]]

    if not vals or max(vals) == 0:
        return "<span class='muted'>—</span>"
    mx = max(vals)
    w = 120
    h = 26
    bw = max(3, (w - (len(vals) - 1) * 2) / len(vals))
    rects = []
    for i, v in enumerate(vals):
        bh = max(1, round((v / mx) * (h - 2), 1))
        x = round(i * (bw + 2), 1)
        y = round(h - bh, 1)
        rects.append(f"<rect x='{x}' y='{y}' width='{bw:.1f}' height='{bh}' rx='1' fill='#2563eb'/>")
    return f"<svg width='{w}' height='{h}' viewBox='0 0 {w} {h}' aria-hidden='true'>{''.join(rects)}</svg>"


def export_html(
    profile: dict[str, Any],
    *,
    df: pd.DataFrame | None = None,
    include_rows: bool = False,
    max_included_rows: int = 100,
) -> tuple[bytes, str, str]:
    """Return a self-contained static HTML report."""
    generated_at = _generated_at()
    src = profile["source"]
    ov = profile["overview"]
    esc = html.escape

    type_mix_str = ", ".join(f"{k}: {v}" for k, v in ov["type_mix"].items())
    dup_str = f"{ov['duplicate_rows']:,} ({ov['duplicate_pct']}%)" if ov["duplicate_rows"] is not None else ov["duplicate_note"]

    col_rows = []
    for c in profile["columns"]:
        notes = "; ".join(c["type_notes"]) if c["type_notes"] else "—"
        s = c["summary"]
        stat_str = "—"
        if c["inferred_type"] in ("integer", "decimal") and s.get("mean") is not None:
            stat_str = f"mean {s['mean']:.4g}, median {s['median']:.4g}, range [{s['min']:.4g}, {s['max']:.4g}]"
        elif c["inferred_type"] == "date/time" and s.get("min"):
            stat_str = f"{s['min'][:10]} → {s['max'][:10]}"
        elif c["inferred_type"] == "boolean":
            stat_str = f"True {s['true_pct']}% / False {s['false_pct']}%"
        elif c["frequent_values"]:
            top = c["frequent_values"][0]
            stat_str = f"Top: {esc(top['label'])} ({top['pct']}%)"
        col_rows.append(
            f"<tr>"
            f"<td><strong>{esc(c['name'])}</strong><div class='muted'>{esc(c['source_dtype'])}</div></td>"
            f"<td><span class='pill'>{esc(c['inferred_type'])}</span></td>"
            f"<td>{c['non_null']:,}</td>"
            f"<td>{c['missing']:,} ({c['missing_pct']}%)</td>"
            f"<td>{c['distinct_count']:,} ({c['distinct_pct']}%)</td>"
            f"<td>{_mini_svg_bar(c)}</td>"
            f"<td>{stat_str}<div class='muted'>{esc(notes)}</div></td>"
            f"</tr>"
        )

    check_items = []
    for chk in profile["quality_checks"]:
        check_items.append(
            f"<li><span class='badge {esc(chk['severity'].lower().replace(' ', '-'))}'>{esc(chk['severity'])}</span> "
            f"<strong>{esc(chk['title'])}</strong> — <span class='muted'>{esc(chk['rule'])}</span></li>"
        )
    if not check_items:
        check_items.append("<li class='muted'>No notable quality flags detected under default rules.</li>")

    raw_section = ""
    if include_rows and df is not None:
        head_df = df.head(max_included_rows)
        headers = "".join(f"<th>{esc(str(c))}</th>" for c in head_df.columns)
        body = []
        for row in head_df.itertuples(index=False, name=None):
            tds = "".join(f"<td>{esc('NULL' if pd.isna(v) else str(v)[:120])}</td>" for v in row)
            body.append(f"<tr>{tds}</tr>")
        raw_section = (
            f"<h2>Sample Rows (first {len(head_df):,})</h2>"
            f"<div class='table-wrap'><table><thead><tr>{headers}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"
        )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dataset Report — {esc(src['filename'])}</title>
<style>
  body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f8fafc;color:#0f172a;line-height:1.45}}
  .wrap{{max-width:1160px;margin:0 auto;padding:24px}}
  h1{{margin:0 0 6px;font-size:1.5rem}} h2{{margin:28px 0 12px;font-size:1.1rem;border-bottom:1px solid #e2e8f0;padding-bottom:6px}}
  .meta{{color:#475569;font-size:.875rem;margin-bottom:20px}}
  .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:12px}}
  .card{{background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:14px}}
  .card .k{{font-size:.78rem;color:#64748b;text-transform:uppercase;letter-spacing:.03em}}
  .card .v{{font-size:1.25rem;font-weight:700;margin-top:4px}}
  .muted{{color:#64748b;font-size:.82rem}}
  .table-wrap{{overflow-x:auto;background:#fff;border:1px solid #e2e8f0;border-radius:8px}}
  table{{width:100%;border-collapse:collapse;font-size:.88rem}}
  th,td{{padding:9px 10px;border-bottom:1px solid #e2e8f0;text-align:left;vertical-align:top}}
  th{{background:#f1f5f9;font-weight:600}}
  .pill{{display:inline-block;padding:2px 8px;border-radius:999px;background:#eff6ff;color:#1d4ed8;font-size:.78rem;font-weight:600}}
  .badge{{display:inline-block;padding:2px 7px;border-radius:4px;font-size:.75rem;font-weight:600}}
  .potential-issue{{background:#fef2f2;color:#b91c1c;border:1px solid #fecaca}}
  .check{{background:#fffbeb;color:#b45309;border:1px solid #fde68a}}
  .info{{background:#f1f5f9;color:#334155;border:1px solid #cbd5e1}}
  ul{{padding-left:20px}} li{{margin:6px 0}}
</style>
</head>
<body>
<div class="wrap">
  <h1>Dataset Profile: {esc(src['filename'])}</h1>
  <div class="meta">
    Format: <strong>{esc(src['format'])}</strong> · Size: <strong>{esc(src['file_size_human'])}</strong> ·
    Generated: <strong>{esc(generated_at)}</strong> ·
    Raw rows embedded: <strong>{'Yes' if include_rows else 'No (aggregates only)'}</strong>
  </div>
  <div class="cards">
    <div class="card"><div class="k">Rows × Columns</div><div class="v">{ov['rows']:,} × {ov['columns']:,}</div></div>
    <div class="card"><div class="k">Estimated Memory</div><div class="v">{esc(ov['memory_human'])}</div><div class="muted">{esc(ov['memory_note'])}</div></div>
    <div class="card"><div class="k">Data-Type Mix</div><div class="v" style="font-size:.95rem">{esc(type_mix_str)}</div></div>
    <div class="card"><div class="k">Missing Cells</div><div class="v">{ov['missing_cells']:,} ({ov['missing_pct']}%)</div><div class="muted">Blanks: {ov['blank_cells']:,}</div></div>
    <div class="card"><div class="k">Duplicate Rows</div><div class="v" style="font-size:1.05rem">{esc(dup_str)}</div></div>
  </div>
  <h2>Data-Quality Checks</h2>
  <ul>{''.join(check_items)}</ul>
  <h2>Column Inventory</h2>
  <div class="table-wrap">
    <table>
      <thead><tr><th>Column</th><th>Type</th><th>Non-null</th><th>Missing</th><th>Distinct</th><th>Distribution</th><th>Summary &amp; Notes</th></tr></thead>
      <tbody>{''.join(col_rows)}</tbody>
    </table>
  </div>
  {raw_section}
</div>
</body>
</html>"""
    stem = src["filename"].rsplit(".", 1)[0]
    return doc.encode("utf-8"), "text/html; charset=utf-8", f"{stem}_report.html"


def generate_report(
    fmt: str,
    profile: dict[str, Any],
    *,
    df: pd.DataFrame | None = None,
    include_rows: bool = False,
) -> tuple[bytes, str, str]:
    """Dispatch report export by format ('html', 'json', or 'csv')."""
    fmt_clean = fmt.lower().strip()
    if fmt_clean == "json":
        return export_json(profile, df=df, include_rows=include_rows)
    if fmt_clean == "csv":
        return export_csv(profile)
    if fmt_clean == "html":
        return export_html(profile, df=df, include_rows=include_rows)
    raise ValueError(f"Unsupported export format '{fmt}'. Choose html, json, or csv.")
