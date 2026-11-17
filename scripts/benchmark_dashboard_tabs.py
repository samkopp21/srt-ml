"""Measure 8c page execution and cached interactions in fresh Python processes.

Run with ``uv run python scripts/benchmark_dashboard_tabs.py``.
Each page gets an isolated AppTest worker, an initial render, an unchanged cached
render, and one meaningful filter change. Timings cover AppTest.run (including
page imports and server computations), not browser rendering, network transfer,
the Streamlit harness import or Python process startup. No training or downloads.
The default JSON output is ignored by Git under outputs/.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = {
    "overview": "1_Overview.py",
    "bank_explorer": "2_Bank_explorer.py",
    "model_performance": "3_Model_performance.py",
    "features": "4_Features.py",
    "data_method": "6_Data_and_method.py",
}
MARKER = "BENCHMARK_RESULT="


def _clean(app) -> None:
    if app.exception:
        raise RuntimeError("; ".join(str(item.message) for item in app.exception))
    if not app.get("plotly_chart"):
        messages = [str(item.value) for kind in ("error", "warning") for item in app.get(kind)]
        raise RuntimeError("No charts were rendered. " + "; ".join(messages))


def worker(page: str) -> dict:
    sys.path.insert(0, str(ROOT / "app"))
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app" / "app_pages" / PAGES[page]), default_timeout=120)
    app.session_state["light_mode"] = False
    start = time.perf_counter()
    app.run()
    first = time.perf_counter() - start
    _clean(app)
    start = time.perf_counter()
    app.run()
    cached = time.perf_counter() - start
    _clean(app)
    before = [chart.proto.spec for chart in app.get("plotly_chart")]
    if page == "overview":
        widget = app.selectbox(key="overview_statistic").set_value("weighted")
        interaction = "State map: median to loan-weighted mean"
    elif page == "bank_explorer":
        cert = int(app.selectbox(key="explorer_cert").value)
        history = app.selectbox(key=f"explorer_history_start_{cert}")
        year = 2000 if "2000" in history.options else int(history.options[len(history.options) // 2])
        widget = history.set_value(year)
        interaction = f"CERT {cert}: history start to {year}"
    elif page == "model_performance":
        widget = app.selectbox(key="performance_group").set_value("hors_top100")
        interaction = "Historical bank group: all banks to smaller banks"
    elif page == "features":
        widget = app.selectbox(key="features_scope").set_value("top100")
        interaction = "SHAP group: all banks to top 100"
    else:
        widget = app.selectbox(key="method_group").set_value("hors_top100")
        interaction = "Panel/Fed control: all banks to smaller banks"
    start = time.perf_counter()
    widget.run()
    filtered = time.perf_counter() - start
    _clean(app)
    after = [chart.proto.spec for chart in app.get("plotly_chart")]
    if before == after:
        raise RuntimeError(f"{page}: the measured filter did not change any chart.")
    return {"page": page, "first_render_seconds": round(first, 4),
            "cached_render_seconds": round(cached, 4),
            "cached_interaction_seconds": round(filtered, 4), "interaction": interaction,
            "charts_changed": before != after, "chart_count": len(after)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=PAGES)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "dashboard_8c_timings.json")
    args = parser.parse_args()
    if args.worker:
        print(MARKER + json.dumps(worker(args.worker)))
        return
    results = []
    for page in PAGES:
        run = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", page],
                             cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                             timeout=240, check=False)
        if run.returncode:
            raise RuntimeError(f"{page} benchmark failed:\n{run.stdout[-2500:]}\n{run.stderr[-6000:]}")
        payload = next((line[len(MARKER):] for line in run.stdout.splitlines() if line.startswith(MARKER)), None)
        if payload is None:
            raise RuntimeError(f"{page} did not return a benchmark result.")
        result = json.loads(payload)
        results.append(result)
        print(f"{page}: first {result['first_render_seconds']:.3f}s; "
              f"cached render {result['cached_render_seconds']:.3f}s; "
              f"cached filter {result['cached_interaction_seconds']:.3f}s", flush=True)
    report = {"measurement": "Isolated AppTest workers; first server-side page execution and cached reruns",
              "includes": "Page imports, file reads, computation and Streamlit script execution",
              "excludes": "Browser paint, network, Python process startup and AppTest harness import",
              "theme": "dark", "python": sys.version.split()[0], "pages": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
