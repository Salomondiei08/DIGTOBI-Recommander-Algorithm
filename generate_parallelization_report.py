"""Generate a markdown report for DIGTOBI parallelization benchmarks."""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.utils.parallel_tools import cpu_count


RESULTS_DIR = Path("results/parallelization")
RAW_TIMES = RESULTS_DIR / "raw_times.json"
SPEEDUP_CSV = RESULTS_DIR / "speedup.csv"
REPORT_PATH = RESULTS_DIR / "report.md"
PLOTS_DIR = RESULTS_DIR / "plots"


def load_results() -> List[Dict[str, Any]]:
    if not RAW_TIMES.exists():
        raise FileNotFoundError("Run benchmark_parallelization.py first to generate raw_times.json")
    return json.load(RAW_TIMES.open())


def gather_hw_info() -> Dict[str, Any]:
    info = {
        "cpu_count": cpu_count(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
    }
    return info


def build_report() -> str:
    results = load_results()
    hw = gather_hw_info()
    df_speedup = pd.read_csv(SPEEDUP_CSV) if SPEEDUP_CSV.exists() else None

    lines: List[str] = []
    lines.append("# DIGTOBI Parallelization Report\n")
    lines.append("## Hardware\n")
    for k, v in hw.items():
        lines.append(f"- **{k}**: {v}")
    lines.append("\n## Dataset & Config\n")
    lines.append("- Dataset: Hacker News fetched via benchmark script\n")
    lines.append("- Metric: EM iteration timing and total runtime\n")
    lines.append("\n## Results\n")
    if df_speedup is not None:
        lines.append(df_speedup.to_markdown(index=False))
    else:
        lines.append("Speedup data not found.")

    lines.append("\n## Plots\n")
    for plot in ["iteration_time.png", "speedup.png", "efficiency.png"]:
        plot_path = PLOTS_DIR / plot
        if plot_path.exists():
            lines.append(f"![{plot}]({plot_path})")

    lines.append("\n## Discussion\n")
    lines.append(
        "- Speedup is sub-linear due to multiprocessing overhead (process startup, inter-process communication).\n"
        "- Efficiency drops as workers increase because per-document work decreases per worker, raising coordination cost.\n"
        "- Memory pressure grows with more workers because topic-word buffers are replicated in each process.\n"
        "- Optimal worker count typically matches physical cores; beyond that, contention and overhead dominate."
    )
    return "\n".join(lines)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report = build_report()
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
