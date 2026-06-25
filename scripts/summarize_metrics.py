#!/usr/bin/env python3
"""Summarize K-DeCore lower-triangular continual-learning metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def metric_value(metrics: dict[str, Any]) -> float:
    if "avr" in metrics:
        return float(metrics["avr"])
    if "avg_f1" in metrics:
        return float(metrics["avg_f1"])
    if "exact_match" in metrics:
        return float(metrics["exact_match"])
    for value in metrics.values():
        if isinstance(value, dict):
            try:
                return metric_value(value)
            except KeyError:
                pass
    raise KeyError(f"Could not find a scalar task metric in keys: {list(metrics)}")


def summarize(stage2_root: Path, tasks: int) -> dict[str, Any]:
    matrix: list[list[float | None]] = [[None for _ in range(tasks)] for _ in range(tasks)]
    raw_files: dict[str, Any] = {}

    for learned in range(1, tasks + 1):
        for evaluated in range(1, learned + 1):
            path = stage2_root / f"task{learned}" / "result" / f"task{evaluated}_test{learned}_metrics.json"
            if not path.exists():
                continue
            metrics = read_json(path)
            raw_files[str(path)] = metrics
            matrix[learned - 1][evaluated - 1] = metric_value(metrics)

    final_row = [value for value in matrix[tasks - 1] if value is not None]
    diagonal = [matrix[i][i] for i in range(tasks) if matrix[i][i] is not None]
    bwt_terms = [
        matrix[tasks - 1][i] - matrix[i][i]
        for i in range(tasks - 1)
        if matrix[tasks - 1][i] is not None and matrix[i][i] is not None
    ]

    return {
        "stage2_root": str(stage2_root),
        "matrix": matrix,
        "final_scores": final_row,
        "AA": sum(final_row) / len(final_row) if final_row else None,
        "BWT": sum(bwt_terms) / len(bwt_terms) if bwt_terms else None,
        "diagonal": diagonal,
        "raw_metric_files": raw_files,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage2-root", required=True)
    parser.add_argument("--tasks", type=int, default=4)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    summary = summarize(Path(args.stage2_root), args.tasks)
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
