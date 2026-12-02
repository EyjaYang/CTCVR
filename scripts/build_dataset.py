"""构建 Ali-CCP v2 解耦分片 Parquet 数据集；从项目根目录用 python -m scripts.build_dataset 运行。"""

import argparse
import json
from pathlib import Path

from src.data.dataset_builder import build_v2_dataset, render_markdown_report
from src.data.protocol import load_protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data_v2.json"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--report-dir", type=Path, default=Path("reports/preprocess_v2"))
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional per-source sample row limit for quick smoke tests; omit for full files.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of worker processes for parallel chunk scanning and encoding (default: 8).",
    )
    args = parser.parse_args()
    if args.max_samples is not None and args.max_samples <= 0:
        parser.error("--max-samples must be positive")
    if args.workers <= 0:
        parser.error("--workers must be positive")

    config = load_protocol(args.config)
    raw_dir = Path(config["raw_data_dir"])
    if args.report_dir.resolve().is_relative_to(raw_dir.resolve()):
        parser.error("--report-dir must be outside raw_data_dir")

    metadata = build_v2_dataset(
        config,
        output_dir=args.output_dir,
        max_samples=args.max_samples,
        workers=args.workers,
        verbose=True,
    )

    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "summary.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.report_dir / "summary.md").write_text(
        render_markdown_report(metadata),
        encoding="utf-8",
    )
    print(f"Done. Reports written to {args.report_dir / 'summary.md'} and {args.report_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
