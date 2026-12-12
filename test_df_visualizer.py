"""Automated tests for Dataset Explorer (loader, profiler, exporter, server, CLI)."""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from df_visualizer.exporter import generate_report
from df_visualizer.loader import LoadError, load_dataset
from df_visualizer.profiler import compute_relationships, compute_scatter, profile_dataset, query_preview
from df_visualizer.server import AppState, create_server

PYTHON = sys.executable
ROOT = Path(__file__).resolve().parent


class TestDatasetExplorer(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _write(self, name: str, content: str) -> Path:
        p = self.dir / name
        p.write_text(content, encoding="utf-8")
        return p

    def test_loader_formats_and_errors(self) -> None:
        csv_path = self._write(
            "sample.csv",
            "id,score,category,flag,created_at,mixed\n"
            "1,10.5,alpha,true,2026-01-01,100\n"
            "2,20.0,beta,false,2026-01-05,200\n"
            "3,15.0,alpha,true,2026-01-10,300\n"
            "4,1000.0,gamma,false,2026-01-15,bad\n"
            "5,, ,true,2026-01-20,500\n"
            "1,10.5,alpha,true,2026-01-01,100\n",
        )
        loaded = load_dataset(csv_path)
        self.assertEqual(loaded.format_name, "csv")
        self.assertEqual(loaded.df.shape, (6, 6))

        tsv_path = self._write("sample.tsv", "a\tb\n1\tx\n2\ty\n")
        self.assertEqual(load_dataset(tsv_path).df.shape, (2, 2))

        semi_path = self._write("semi.csv", "a;b\n1;x\n2;y\n")
        semi_loaded = load_dataset(semi_path)
        self.assertEqual(semi_loaded.delimiter, ";")
        self.assertEqual(semi_loaded.df.shape, (2, 2))

        jsonl_path = self._write("records.jsonl", '{"a":1,"b":"x"}\n{"a":2,"b":"y"}\n')
        self.assertEqual(load_dataset(jsonl_path).df.shape, (2, 2))

        empty_path = self._write("empty.csv", "")
        with self.assertRaises(LoadError) as ctx_empty:
            load_dataset(empty_path)
        self.assertEqual(ctx_empty.exception.code, "empty_file")

        bad_ext = self._write("data.xyz", "hello")
        with self.assertRaises(LoadError) as ctx_ext:
            load_dataset(bad_ext)
        self.assertEqual(ctx_ext.exception.code, "unsupported_format")

        pq_path = self._write("data.parquet", "not-real")
        if importlib.util.find_spec("pyarrow") is None:
            with self.assertRaises(LoadError) as ctx_pq:
                load_dataset(pq_path)
            self.assertEqual(ctx_pq.exception.code, "missing_dependency")
            self.assertIn("pyarrow", ctx_pq.exception.hint)

    def test_profiler_relationships_preview_and_exports(self) -> None:
        csv_path = self._write(
            "sales.csv",
            "id,amount,units,region,active,date,notes\n"
            "1,10.0,1,North,True,2026-01-01,10\n"
            "2,20.0,2,South,False,2026-01-02,20\n"
            "3,30.0,3,North,True,2026-01-03,30\n"
            "4,40.0,4,East,True,2026-01-04,40\n"
            "5,50.0,5,South,False,2026-01-05,50\n"
            "6,500.0,6,North,True,2026-01-06,oops\n"
            "7,,7, ,False,2026-01-07,70\n"
            "1,10.0,1,North,True,2026-01-01,10\n",
        )
        loaded = load_dataset(csv_path)
        loaded.df["date"] = loaded.df["date"].astype("datetime64[ns]")
        prof = profile_dataset(loaded)

        self.assertEqual(prof["overview"]["rows"], 8)
        self.assertEqual(prof["overview"]["columns"], 7)
        self.assertEqual(prof["overview"]["duplicate_rows"], 1)
        self.assertEqual(prof["missingness"]["matrix"]["mode"], "exact")

        col_map = {c["name"]: c for c in prof["columns"]}
        self.assertGreaterEqual(col_map["amount"]["summary"]["outlier_count"], 1)
        self.assertIsNotNone(col_map["notes"]["coercion_issue"])
        self.assertEqual(col_map["region"]["blank_count"], 1)

        rel = compute_relationships(loaded.df, prof["columns"], method="pearson")
        self.assertIn("amount", rel["numeric_columns"])
        self.assertIn("units", rel["numeric_columns"])
        self.assertIsNotNone(rel["num_vs_cat"])

        scat = compute_scatter(loaded.df, "units", "amount")
        self.assertEqual(scat["valid_pairs"], 7)

        prev_dups = query_preview(loaded.df, special={"special": "duplicates"})
        self.assertEqual(prev_dups["filtered_rows"], 2)

        prev_null = query_preview(loaded.df, filters=[{"column": "amount", "op": "is_null"}])
        self.assertEqual(prev_null["filtered_rows"], 1)

        prev_range = query_preview(loaded.df, filters=[{"column": "units", "op": "range", "min": "3", "max": "6"}])
        self.assertEqual(prev_range["filtered_rows"], 4)

        # Exports (aggregates only by default, strict JSON)
        j_bytes, _, _ = generate_report("json", prof, df=loaded.df, include_rows=False)
        j_obj = json.loads(j_bytes.decode("utf-8"))
        self.assertEqual(j_obj["schema_version"], "1.0")
        self.assertNotIn("rows", j_obj)

        c_bytes, _, _ = generate_report("csv", prof)
        rows = list(csv.DictReader(io.StringIO(c_bytes.decode("utf-8"))))
        self.assertEqual(len(rows), 7)

        h_bytes, _, _ = generate_report("html", prof, df=loaded.df, include_rows=False)
        self.assertIn(b"Dataset Profile: sales.csv", h_bytes)

    def test_edge_cases_inf_xss_and_high_cardinality(self) -> None:
        rows = ["<script>alert(1)</script>,inf_col,free_text"]
        for i in range(65):
            val = "inf" if i == 0 else str(i * 1.5)
            rows.append(f"val_{i},{val},unique_sentence_number_{i}_with_text")
        p = self._write("edge.csv", "\n".join(rows) + "\n")
        loaded = load_dataset(p)
        prof = profile_dataset(loaded)
        col_map = {c["name"]: c for c in prof["columns"]}

        self.assertEqual(col_map["inf_col"]["summary"]["non_finite_count"], 1)
        self.assertTrue(col_map["free_text"]["is_high_cardinality"])
        self.assertTrue(col_map["free_text"]["summary"]["chart_suppressed"])

        j_bytes, _, _ = generate_report("json", prof)
        json.loads(j_bytes.decode("utf-8"))  # Must be strict valid JSON (no NaN/Inf)

        h_bytes, _, _ = generate_report("html", prof)
        self.assertNotIn(b"<script>alert(1)</script>", h_bytes)
        self.assertIn(b"&lt;script&gt;alert(1)&lt;/script&gt;", h_bytes)

    def test_http_server_and_cli_errors(self) -> None:
        csv_path = self._write(
            "web.csv",
            "x,y,grp\n1,2,a\n2,4,b\n3,6,a\n4,8,b\n5,10,a\n",
        )
        state = AppState(csv_path, {})
        httpd = create_server("127.0.0.1", 0, state)
        port = httpd.server_address[1]
        state.start_background_load()

        import threading
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            for _ in range(40):
                with opener.open(f"http://127.0.0.1:{port}/api/status") as r:
                    st = json.loads(r.read().decode("utf-8"))
                if st["ready"]:
                    break
                time.sleep(0.05)
            self.assertTrue(st["ready"])

            with opener.open(f"http://127.0.0.1:{port}/") as r:
                self.assertIn(b"Dataset Explorer", r.read())
            with opener.open(f"http://127.0.0.1:{port}/api/profile") as r:
                prof = json.loads(r.read().decode("utf-8"))
                self.assertEqual(prof["overview"]["rows"], 5)
            with opener.open(f"http://127.0.0.1:{port}/api/relationships?method=spearman") as r:
                rel = json.loads(r.read().decode("utf-8"))
                self.assertEqual(rel["method"], "spearman")
            with opener.open(f"http://127.0.0.1:{port}/api/scatter?x=x&y=y") as r:
                scat = json.loads(r.read().decode("utf-8"))
                self.assertEqual(scat["valid_pairs"], 5)
            with opener.open(f"http://127.0.0.1:{port}/api/preview?page=1&page_size=25") as r:
                prev = json.loads(r.read().decode("utf-8"))
                self.assertEqual(prev["total_rows"], 5)
            for fmt in ("json", "csv", "html"):
                with opener.open(f"http://127.0.0.1:{port}/api/export?format={fmt}") as r:
                    self.assertEqual(r.status, 200)

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/reload",
                data=json.dumps({"max_rows": 3}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req) as r:
                self.assertEqual(r.status, 202)
            for _ in range(40):
                with opener.open(f"http://127.0.0.1:{port}/api/status") as r:
                    st2 = json.loads(r.read().decode("utf-8"))
                if st2["ready"]:
                    break
                time.sleep(0.05)
            with opener.open(f"http://127.0.0.1:{port}/api/profile") as r:
                self.assertEqual(json.loads(r.read().decode("utf-8"))["overview"]["rows"], 3)
        finally:
            httpd.shutdown()
            httpd.server_close()

        # CLI failure modes (no tracebacks)
        res_missing = subprocess.run(
            [PYTHON, str(ROOT / "df_visualize.py"), str(self.dir / "nope.csv"), "--no-browser"],
            capture_output=True, text=True,
        )
        self.assertNotEqual(res_missing.returncode, 0)
        self.assertNotIn("Traceback", res_missing.stderr)

        res_no_args = subprocess.run(
            [PYTHON, str(ROOT / "df_visualize.py")],
            capture_output=True, text=True,
        )
        self.assertEqual(res_no_args.returncode, 2)

        # Busy port suggestion test
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as blocker:
            blocker.bind(("127.0.0.1", 0))
            blocker.listen(1)
            busy_port = blocker.getsockname()[1]
            res_busy = subprocess.run(
                [PYTHON, str(ROOT / "df_visualize.py"), str(csv_path), "--port", str(busy_port), "--no-browser"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(res_busy.returncode, 0)
            self.assertIn("--port", res_busy.stderr)

        # Two create_server calls on the same port must raise OSError rather than double-binding
        s1 = create_server("127.0.0.1", 0, state)
        try:
            with self.assertRaises(OSError):
                create_server("127.0.0.1", s1.server_address[1], state)
        finally:
            s1.server_close()


if __name__ == "__main__":
    unittest.main()
