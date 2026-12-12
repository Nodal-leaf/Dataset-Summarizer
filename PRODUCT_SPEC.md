# Dataset Explorer — Product Specification

## Product summary

Dataset Explorer is a lightweight local application for quickly understanding a tabular dataset. A user runs one Python command, the app identifies and loads a supported file, computes useful profiling information, and opens an interactive browser-based dashboard. The experience should feel quick, calm, and clear: show the shape and quality of the data first, then let users inspect details without requiring notebook code.

## Goals

- Turn a local dataset into a useful first-pass profile with one command.
- Make data shape, types, missingness, distributions, and quality issues easy to scan.
- Let users move from a chart or quality signal to the rows and columns behind it.
- Keep analysis local by default and responsive on ordinary laptop-sized datasets.
- Provide useful report exports without turning the application into a full BI platform.

### Non-goals

- Data editing, transformation pipelines, or database management.
- Cloud hosting, accounts, collaboration, or persistent project workspaces.
- Replacing a notebook or specialized statistical/BI software.
- Automatically correcting data or making opaque claims about data quality.

## Entry point and supported inputs

```text
python df_visualize.py [DATASET_PATH]
```

- `DATASET_PATH` is a file path. If omitted, show concise CLI help and an interactive file picker only when a supported terminal picker is available; otherwise exit with usage and examples.
- Detect format from the extension, then validate by attempting a safe parse. Do not silently reinterpret an unreadable file as another format.
- Initial `[SUPPORTED_FORMATS]` recommendation: CSV (`.csv`), TSV (`.tsv`), Parquet (`.parquet`, `.pq`), Excel (`.xlsx`, `.xls`), JSON records/lines (`.json`, `.jsonl`, `.ndjson`), and Feather (`.feather`, `.arrow`). Clearly report optional dependency requirements for formats that need them.
- Treat input as read-only. For delimited text, offer delimiter/encoding inference with a visible override in the load error/recovery flow. For spreadsheets, provide sheet selection when more than one sheet exists.
- The CLI prints the resolved file path, detected type, and local URL; it opens the browser automatically unless `--no-browser` is supplied. Support `--host` and `--port` for local launch control. Bind to loopback by default.
- On startup failure, print a short actionable message and exit nonzero. Never print a traceback unless debug mode is enabled.

## Primary user flow

1. Run the command with a dataset path.
2. See a brief terminal status while the app validates and profiles the file.
3. Browser opens to the Overview page with an understandable loading/progress state.
4. Scan the dataset summary and quality signals.
5. Select a column, inspect its profile, distribution, and sample values.
6. Filter/sort the preview or compare columns with charts.
7. Export a report in a chosen format.

## Information architecture

Use a compact top bar with dataset name/path, load status, and report export. A simple left navigation or tab strip contains **Overview**, **Columns**, **Relationships**, and **Data Preview**. Keep the current dataset context visible and make the selected column/filter state apparent. Avoid nested menus and dashboard-builder concepts.

## Essential features

### 1. Dataset overview

At the top of Overview, show a concise set of summary cards:

- Rows × columns, with exact counts and readable number formatting.
- Memory footprint, with units and a note that this is estimated in-memory size.
- Column count and detected data-type mix.
- Missing cells and missing-cell percentage.
- Duplicate-row count/percentage when it can be computed within the resource budget.

Below the cards, show a column inventory table with column name, inferred type, non-null count, missing percentage, distinct count, and a small distribution/missingness indicator. Allow sorting by each metric and clicking a row to open that column’s profile. Use readable type labels (integer, decimal, text, boolean, date/time, category, other); preserve the source type separately where relevant.

### 2. Interactive data preview

- Render a virtualized table so scrolling does not create a DOM element for every row.
- Default to the first page, with configurable page size (25/50/100), next/previous controls, and total row count. Keep paging state when a column is sorted or a filter is applied where practical.
- Sort by one column at a time, with clear ascending/descending indicators. Handle nulls consistently and show the active sort.
- Allow horizontal scrolling, sticky headers, column resizing, and column show/hide selection. Keep row numbers visible.
- Add lightweight per-column filters appropriate to type: text contains/equality, numeric/date range, and categorical value selection. Show active filters as removable chips and provide a clear-all action.
- Render nulls and invalid values distinctly; truncate long values in cells but expose the full value on focus/hover and support keyboard navigation.

### 3. Statistical summaries and distributions

- Numeric columns: count, missing, mean, standard deviation, min, quartiles, median, max, and a compact histogram/box plot.
- Categorical/text columns: count, missing, distinct values, most frequent values and counts, plus a bar chart for top categories. Group the remainder as “Other” and label truncation.
- Date/time columns: valid range, missing count, and a time-binned count chart when there are enough valid values.
- Boolean columns: true/false/null counts and proportions.
- Make chart axes, units, binning, and sample/approximation status legible. Chart selections should filter or highlight the related preview rows when feasible.
- Use sensible defaults and avoid rendering a chart for high-cardinality text as if every value were a category.

### 4. Missing-value analysis

- Show total missing cells and percentage across the dataset.
- Provide a column-level sorted bar/list with missing count and percentage, using both text labels and color/shape cues so color is not the only signal.
- Provide a compact missingness matrix only when the dataset is small enough to remain legible; otherwise use the ranked bar view.
- Distinguish true nulls from blank strings and optionally inferred invalid values. Explain the missing-value rule used.
- Clicking a column’s missing indicator filters the preview to missing rows.

### 5. Individual column profiling

For each selected column, show its name, inferred type, non-null count, missingness, distinct count, and type-specific summary. Include:

- **Uniqueness/cardinality:** distinct count and distinct percentage; flag likely identifier columns with a transparent rule (for example, near-unique values), not as a definitive semantic claim.
- **Frequent values:** top values with counts and percentages, including null when useful.
- **Outliers:** for numeric columns, show potential outlier count using a documented default such as the 1.5×IQR rule; label as candidates, not errors. Offer a scatter/box view and a preview filter for flagged rows.
- **Value examples:** a small sample of actual values, with long values safely truncated.
- **Type notes:** indicate failed coercions or mixed representations where detected.

### 6. Correlation and relationships

- Numeric correlation matrix using Pearson by default; allow Spearman as a simple option. Display coefficient values on hover or in cells, and use a diverging color scale centered at zero.
- Exclude columns with insufficient valid pairs and disclose the minimum valid-pair threshold. Warn that correlation does not imply causation.
- Clicking a matrix cell opens a pairwise scatter plot; use sampling for dense datasets and show the sampled row count.
- Provide a simple relationship view for numeric versus categorical columns (grouped box/summary plot) and categorical pairs only when cardinalities are low enough. Avoid automatic pairwise explosion.

### 7. Data-quality assessment

Show a prioritized, explainable list of checks with status, count, and a way to inspect affected rows:

- Exact duplicate rows.
- Missing values, blank strings, and invalid values relative to inferred type.
- Potential numeric outliers (documented rule).
- Mixed type/format values in otherwise consistent columns.
- Constant columns, near-unique columns, and suspiciously high cardinality.
- Date parsing failures and values outside an observed range where a clear rule exists.

Use neutral labels such as “Check” or “Potential issue.” Do not assign a single opaque quality score. If a summary score is later added, expose its calculation and keep the individual checks visible.

### 8. Interactive charts, filters, and column selection

- Charts share a small visual language: consistent typography, restrained palette, labeled axes, readable tooltips, and empty states.
- Chart interactions should support selecting a category/bin to filter or highlight relevant rows when practical.
- Include a searchable column selector for the profile and comparison views.
- Keep filters and selected columns consistent while navigating among sections; provide a visible reset action.
- Ensure all controls have labels, keyboard focus, and non-color cues. Prefer responsive layouts and avoid chart animations that delay interaction.

### 9. Exportable analysis reports

Initial `[OUTPUT_FORMATS]` recommendation: **HTML** (self-contained interactive report where practical), **JSON** (machine-readable profile), and **CSV** (column-level summary table). Offer a clear export menu and report timestamp, source filename, and analysis settings.

- Export only analysis metadata and aggregate results by default; do not embed raw rows unless a user explicitly chooses a data-inclusive export.
- HTML should preserve the overview, column summaries, quality checks, and charts as static or lightweight interactive visuals.
- JSON should use a documented, versioned schema and represent non-finite numbers/nulls safely.
- CSV should include one row per column with type, counts, missingness, cardinality, and numeric summary fields where applicable.
- Show progress for large exports and a clear completion/download state. Handle write permissions and invalid destinations with an actionable message.

## Visual and interaction direction

- Clean, modern, light-first interface with an optional dark theme if it can be implemented without compromising contrast.
- Neutral canvas, clear typographic hierarchy, subtle borders, and one restrained accent color. Reserve saturated status colors for quality cues.
- Prioritize dense but scannable content: summary cards, compact tables, small multiples, and progressive disclosure in column details.
- Use consistent spacing and align chart/table edges. Avoid decorative gradients, excessive cards, oversized hero sections, and unnecessary motion.
- Use plain-language labels and explain statistical terms inline with short tooltips.
- Responsive desktop-first design; at narrow widths, stack summary cards and keep tables horizontally scrollable.

## Loading, performance, and resource behavior

- Show staged progress: **Opening file → Reading rows → Profiling columns → Preparing dashboard**. Use indeterminate progress when an exact percentage is unavailable; never imply precision that the parser cannot provide.
- Keep the shell visible during loading and make the current stage clear. For very large files, show an early overview and allow approximate/sampled profiling with an explicit label.
- Load/profile data in a background worker so the frontend can render loading and error states. Keep the UI responsive while computations run.
- Use bounded sampling or approximate algorithms for expensive metrics (large distinct counts, correlations, quantiles); disclose when results are approximate and provide configuration only when it materially helps.
- Avoid materializing duplicate copies of the full dataset. Cache computed summaries for the current session and invalidate them when analysis options change.
- Set an initial target of opening the dashboard within a few seconds for ordinary files up to roughly 100 MB on a typical laptop; performance depends on format and hardware. For larger inputs, communicate progress and use bounded work.
- Avoid silently dropping rows or columns. If a configured limit is reached, state the limit and what was sampled or skipped.

## Errors and recovery

Every error should say what happened and what the user can do next. Cover:

- Missing path, unsupported extension, nonexistent file, permission denied, and corrupted/invalid input.
- Optional reader dependency missing, with the exact install command/package.
- Ambiguous delimiter, encoding, or spreadsheet sheet selection.
- Empty file, empty sheet, no tabular data, or malformed records with row/context when available.
- File too large or resource limit reached, with an option to retry using sampling/limited rows where supported.
- Browser port unavailable, with a suggested alternate port.
- Export destination unavailable or report generation failure.

Keep the CLI output concise, preserve diagnostic detail in an expandable frontend error panel, and provide retry/back-to-file actions where meaningful. Do not expose sensitive data in logs or errors.

## Accessibility and usability requirements

- Meet WCAG AA contrast for text and controls; do not encode status by color alone.
- Support keyboard navigation through navigation, filters, tables, chart controls, dialogs, and export actions.
- Provide accessible names and descriptions for charts; include an equivalent data table or summary for key visualizations.
- Use understandable number/date formatting while preserving exact values in tooltips/details.
- Keep a consistent back/section navigation and indicate the current location and active dataset.

## Acceptance criteria

- Running `python df_visualize.py path/to/data` detects a supported type, loads it, starts the local frontend, and opens the browser with a useful overview.
- Unsupported, unreadable, empty, and dependency-blocked inputs produce concise, actionable errors without an unhandled traceback in normal mode.
- The overview reports rows, columns, estimated memory, data types, and missingness; the column inventory is sortable and opens profiles.
- Preview supports paging, sorting, column selection, and type-appropriate filters without freezing on the declared target dataset size.
- Column profiles provide appropriate summary statistics, cardinality, frequent values, and numeric outlier candidates.
- Relationship analysis shows numeric correlations with pair counts/sampling disclosure and supports inspection of a selected pair.
- Quality findings are explainable and can navigate to affected rows when possible.
- Reports export in HTML, JSON, and CSV and identify the source and analysis timestamp.
- Loading, empty, and error states are present, and core flows are keyboard operable.

## Decisions to confirm during implementation

The placeholders `[SUPPORTED_FORMATS]` and `[OUTPUT_FORMATS]` are not defined in the starter repository. This specification proposes initial sets above; confirm parser dependencies and whether HTML/JSON/CSV is the desired report set before implementation. The backend/frontend technology is intentionally unspecified so the implementation can choose the lightest stack that meets local-launch, responsiveness, and interactivity needs.
