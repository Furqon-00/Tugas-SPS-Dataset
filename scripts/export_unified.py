"""Export recordings from the 8 raw datasets into unified CSV files (Section 1.5, Code 6.5).

Example:
    python scripts/export_unified.py .. sample_data --max-per-dataset 14
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_PYTHON_DIR = _SCRIPT_DIR.parent / "python"
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from enose_sps import loaders


def _safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")


def _select_evenly(recs: list, limit: int) -> list:
    if limit <= 0 or len(recs) <= limit:
        return recs
    # Try to preserve class diversity by picking round-robin across labels
    by_label: dict[str, list] = {}
    for r in recs:
        by_label.setdefault(str(r.label), []).append(r)
    selected = []
    buckets = list(by_label.values())
    idx = 0
    while len(selected) < limit:
        added = False
        for b in buckets:
            if idx < len(b) and len(selected) < limit:
                selected.append(b[idx])
                added = True
        if not added:
            break
        idx += 1
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description="Export 8 e-nose datasets to unified CSV format.")
    parser.add_argument("datasets_dir", type=Path, help="Path to folder containing the 8 dataset folders")
    parser.add_argument("output_dir", type=Path, help="Output folder (e.g., sample_data)")
    parser.add_argument(
        "--max-per-dataset",
        type=int,
        default=14,
        help="Maximum recordings exported per dataset (0 = all)",
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=list(loaders.DATASET_LOADERS.keys()),
        help="Subset of dataset keys to export",
    )
    args = parser.parse_args()

    total = 0
    for key in args.datasets:
        loader_fn = loaders.DATASET_LOADERS.get(key)
        if loader_fn is None:
            print(f"[WARN] Unknown dataset key: {key}")
            continue
        print(f"Loading '{key}' from {args.datasets_dir} ...")
        recs = loader_fn(args.datasets_dir)
        chosen = _select_evenly(recs, args.max_per_dataset)
        out_sub = args.output_dir / key
        out_sub.mkdir(parents=True, exist_ok=True)
        for rec in chosen:
            fname = f"{_safe_name(rec.name)}_{_safe_name(rec.label)}.csv" if rec.label else f"{_safe_name(rec.name)}.csv"
            loaders.save_unified_csv(rec, out_sub / fname)
        print(f"  -> loaded {len(recs)}, exported {len(chosen)} CSV files to {out_sub}")
        total += len(chosen)

    print(f"Done. Exported {total} unified CSV recordings in total.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
